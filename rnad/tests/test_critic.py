"""方策とは別の価値ネット（MMDConfig.critic、`--critic`）の検査（CPU）。tsuitate_rl が要る。

    .venv/bin/python rnad/tests/test_critic.py

- critic を使わない update は従来と同じ（critic を作らず、真実が batch にあっても結果が変わらない）
- critic を使うと、変わるのは A だけ: 方策の行の選び方・歩の並び（乱数）は同じで、pol_scale 0 なら方策のネットは使わない run と
  ビット単位で同じになる（critic も真実も、A 以外の道で方策のネットへ入らない）
- A は critic の価値から作った GAE で、方策のネットの観測は真実の有無で変わらない
- 同じ batch で繰り返すと critic の予測が当たるようになる。育ったネットから始めた最初の critic の価値は、そのネットの価値と同じ
- 2更新 → 保存 → 読み込み → 2更新 が、4更新を続けたものと一致する。書き出すネットの形は変わらない
- critic_adv auto は、critic の予測が価値の頭を超えるまで方策のネットに何も入れず、超えたら切り替わって戻らない
- train_rnad.py: --critic truth / obs で序盤の強制・報酬の整形と一緒に回り、--fast-collect・--device-batch・--pipeline とも使える
"""

import argparse
import io
import json
import pathlib
import subprocess
import sys
import tempfile

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import tsuitate_rl  # noqa: E402
import mmd  # noqa: E402
from mmd import MMDLearner, make_config, player_lambda_returns  # noqa: E402
from model import PolicyValueNet  # noqa: E402
from rnad import collect  # noqa: E402

DEV = torch.device("cpu")
TRAIN = HERE.parent / "train_rnad.py"
BOOK = HERE.parents[2] / "tsuitate-bot" / "rl_openings.json"


def net():
    torch.manual_seed(0)
    return PolicyValueNet(8, 1, 91).eval()


def batch(truth, seed=7):
    env = tsuitate_rl.VecEnv(8, seed=seed, auto_reset=False, planes=91)
    return collect(env, net(), DEV, generator=torch.Generator().manual_seed(seed), compact_legal=True, actor_extras=True,
                   truth=truth)


def check_fast_collect():
    """速い収集でも、真実を含む batch がビット単位で同じ"""
    def one(fast):
        env = tsuitate_rl.VecEnv(8, seed=7, auto_reset=False, planes=91)
        return collect(env, net(), DEV, generator=torch.Generator().manual_seed(7), compact_legal=True, actor_extras=True,
                       truth=True, fast=fast)
    ref = one("")
    for fast in ("py", "rust"):
        b = one(fast)
        assert set(b) == set(ref) and b["truth"].dtype == ref["truth"].dtype
        for k in ("truth", "obs", "action", "mu_logp"):
            assert torch.equal(b[k], ref[k]), (fast, k)


def learner(critic="", **kw):
    return MMDLearner(net(), make_config(critic=critic, **{"filter": "none", "steps": 2, **kw}), DEV, seed=3)


def equal(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.net.parameters(), b.net.parameters()))


def check_off_is_unchanged():
    a, b = learner(), learner()
    ia, ib = a.update(batch(False)), b.update(batch(True))
    assert equal(a, b) and a.critic is None and "critic" not in a.state_dict()
    assert ia["loss_v"] == ib["loss_v"] and "critic_mse" not in ia


def check_only_changes_advantage():
    x = batch(True)
    runs = {c: learner(c, pol_scale=0.0) for c in ("", "obs", "truth")}
    for le in runs.values():
        le.update(x)
        le.update(x)
    assert equal(runs[""], runs["obs"]) and equal(runs[""], runs["truth"])
    runs = {c: learner(c) for c in ("", "obs", "truth")}
    for le in runs.values():
        le.update(x)
    assert not equal(runs[""], runs["truth"]) and not equal(runs["obs"], runs["truth"])


def check_advantage():
    """prepare に渡る A が critic の価値から作った GAE で、価値の目標は方策のネットの価値から作ったまま"""
    x = batch(True)
    le = learner("truth")
    seen = {}
    real = le.prepare

    def spy(b, adv, g_td, v_act, *rest, **kw):
        seen.update(adv=adv, g_td=g_td)
        return real(b, adv, g_td, v_act, *rest, **kw)

    le.prepare = spy
    le._ensure_critic()
    v = mmd.critic_values(le.critic, x, DEV)
    le.update(x)
    assert torch.allclose(seen["adv"], player_lambda_returns(x, v, le.cfg.gae_lambda) - v, atol=1e-6)
    assert torch.equal(seen["g_td"], player_lambda_returns(x, x["v_actor"].float(), le.cfg.td_lambda))


def check_learns():
    x = batch(True)
    for c in ("obs", "truth"):
        le = learner(c, lr=(1e-3, 0, 1e-3, 1e-3))
        infos = [le.update(x) for _ in range(12)]
        # TD(λ) の目標は critic 自身の価値で動くので、動かない目標（報酬の合計）への誤差で見る
        assert infos[-1]["critic_mse"] < 0.9 * infos[0]["critic_mse"], (c, infos[0]["critic_mse"], infos[-1]["critic_mse"])
        assert infos[-1]["own_mse"] == infos[0]["own_mse"]  # 同じ batch の行動時の価値
    le = learner("truth")  # 育ったネットから始めたとき
    le.start_from(le.net.state_dict(), le.net.state_dict(), 100, source="x")
    le._ensure_critic()
    assert (mmd.critic_values(le.critic, x, DEV) - x["v_actor"]).abs().max() < 2e-3


def check_resume():
    xs = [batch(True, s) for s in (1, 2, 3, 4)]
    a, b = learner("truth"), learner("truth")
    for x in xs:
        a.update(x)
    for x in xs[:2]:
        b.update(x)
    buf = io.BytesIO()
    torch.save(b.state_dict(), buf)
    buf.seek(0)
    c = learner("truth")
    c.load_state_dict(torch.load(buf, weights_only=True))
    for x in xs[2:]:
        c.update(x)
    assert equal(a, c)
    for x, y in zip(a.critic.parameters(), c.critic.parameters()):
        assert torch.equal(x, y)
    assert set(a.state_dict()["net"]) == set(net().state_dict())
    try:
        c.apply_cfg(make_config(critic="obs"))
        raise AssertionError("止まるはず")
    except ValueError:
        pass
    try:
        learner("truth").update(batch(False))
        raise AssertionError("止まるはず")
    except ValueError:
        pass


def check_auto():
    """critic_adv auto: 予測が価値の頭を超えるまでは方策のネットが critic なしの run と一致し、超えたら切り替わって戻らない"""
    x = batch(True)
    keep = mmd.CRITIC_AUTO_WINDOW
    mmd.CRITIC_AUTO_WINDOW = 3
    try:
        lr = (1e-3, 0, 1e-3, 1e-3)
        a, b = learner("", lr=lr), learner("truth", critic_adv="auto", lr=lr)
        for _ in range(2):  # 窓が埋まるまで
            a.update(x)
            assert b.update(x)["critic_adv"] == 0.0
        assert equal(a, b)
        on = [b.update(x)["critic_adv"] for _ in range(8)]  # 同じ batch なので critic だけが当たるようになる
        assert on[-1] == 1.0 and on == sorted(on), on
        c = learner("truth", critic_adv="auto", lr=lr)
        c.load_state_dict(b.state_dict())
        assert c.critic_on and c.update(x)["critic_adv"] == 1.0
        d = learner("truth", critic_adv="auto", lr=lr)  # critic のほうが悪いあいだは切り替わらない
        assert not any(d._critic_for_adv(g) for g in (-0.1, -0.2, -0.1, 0.05, -0.1))
    finally:
        mmd.CRITIC_AUTO_WINDOW = keep
    try:
        make_config(critic_adv="auto")
        raise AssertionError("止まるはず")
    except ValueError:
        pass


def run_train(out, *extra):
    cmd = [sys.executable, str(TRAIN), "--algo", "mmd", "--init", "none", "--anchor", "none", "--eval-every", "0",
           "--channels", "8", "--blocks", "1", "--batch", "4", "--compact-legal", "--device", "cpu", "--threads", "1",
           "--planes", "91", "--steps", "2", "--export-current", "--export-every", "2", "--seed", "1", "--out", str(out),
           *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


def check_train():
    game = ["--open-book", str(BOOK), "--open-p", "1.0", "--shape", "d_capture_value=0.02,king_attack=0.03",
            "--shape-cap", "1.0"]
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        sizes = {}
        for c in ("", "obs", "truth"):
            p = run_train(d / f"r{c}", *game, *(["--critic", c] if c else []))
            assert p.returncode == 0, p.stderr[-2000:]
            rows = [json.loads(x) for x in open(d / f"r{c}" / "log.jsonl")]
            assert ("critic_mse" in rows[-1]) == bool(c)
            sizes[c] = (d / f"r{c}" / "current_2.bin").stat().st_size
        assert len(set(sizes.values())) == 1, sizes
        # 本線の形: 蒸留・補助ヘッド・切り替えと一緒に回り、保存から続けられる
        full = ["--open-book", str(BOOK), "--open-p", "1.0", "--critic", "truth", "--critic-adv", "auto", "--aux-class", "0.1",
                "--aux-escape", "--distill-teacher", str(d / "r" / "current_2.bin"), "--distill", "0.1"]
        for steps in ("2", "4"):
            p = run_train(d / "full", *full, "--steps", steps)
            assert p.returncode == 0, p.stderr[-2000:]
        rows = [json.loads(x) for x in open(d / "full" / "log.jsonl")]
        rows = [r for r in rows if "critic_mse" in r]
        assert len(rows) == 4 and all(r["critic_adv"] == 0.0 and r["distill_w"] == 0.1 for r in rows)
        # 速い収集・重ねた収集・観測を1回だけ送る更新とも一緒に回り、速い収集と device_batch は結果を変えない
        plain = run_train(d / "plain", *game, "--critic", "truth")
        fast = run_train(d / "fast", *game, "--critic", "truth", "--fast-collect", "rust", "--device-batch")
        pipe = run_train(d / "pipe", *full, "--fast-collect", "rust", "--device-batch", "--pipeline")
        for p in (plain, fast, pipe):
            assert p.returncode == 0, p.stderr[-2000:]
        assert (d / "plain" / "current_2.bin").read_bytes() == (d / "fast" / "current_2.bin").read_bytes()


CHECKS = {k[6:]: f for k, f in list(globals().items()) if k.startswith("check_")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="回す検査（省くと全部）")
    for k in ap.parse_args().names or CHECKS:
        CHECKS[k]()
        print(f"ok {k}")
