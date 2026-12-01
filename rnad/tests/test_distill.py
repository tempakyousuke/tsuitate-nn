"""オンポリシー蒸留（MMDConfig.distill、`--distill-teacher`）の検査（CPU）。tsuitate_rl（planes=171 が使える版）が要る。

    .venv/bin/python rnad/tests/test_distill.py

- distill=0 の update は教師を通さず、教師を持たせても持たせなくてもビット単位で同じ（従来と同じ）
- 蒸留の項は、密な softmax で書いた参照（合法手の上の KL(π_生徒 ‖ π_教師) と価値の二乗誤差）と損失・勾配が一致する。
  教師は生徒より少ないプレーン（観測の先頭）を読む
- 同じ batch で繰り返すと蒸留の KL が下がり、最善手の一致が上がる。教師の重みは動かない
- 重みの予定（distill_decay）: 始めまで一定、終わりで 0。0 になった更新は蒸留なしの学習器とビット単位で同じ
- 教師の入力が生徒より多い・教師なしで distill > 0、は止まる
- 再開: 4更新を続けたものと 2更新→保存→読み込み→2更新が一致する（蒸留の行の間引きの乱数も持ち回る）
- train_rnad.py: --algo mmd --distill-teacher <.bin> で回り（再開も）、ログに distill_w などが出る。--distill-decay の
  終わりの後は教師を通さない。R-NaD とは止まる。教師なしの --distill は止まる。別の教師での再開は止まる
"""

import copy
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
from export_weights import write as write_weights  # noqa: E402
from mmd import MMDConfig, MMDLearner, make_config  # noqa: E402
from model import PolicyValueNet  # noqa: E402
from rnad import cfg_diff, collect  # noqa: E402

DEV = torch.device("cpu")
TRAIN = HERE.parent / "train_rnad.py"
STUDENT_PLANES = 171
STUDENT_EXTRAS = ["opp_board", "drop_fouls"]


def student(seed=0):
    torch.manual_seed(seed)
    return PolicyValueNet(16, 1, STUDENT_PLANES, STUDENT_EXTRAS).eval()


def teacher(seed=5):
    # 生徒より少ないプレーン（v7 = 150枚）・別の形のネット
    torch.manual_seed(seed)
    t = PolicyValueNet(8, 2, 150, ["ray_hits"]).eval()
    with torch.no_grad():
        # 乱数初期化のままだと方策がほぼ一様で KL が小さすぎるので、方策の頭を鋭くする
        t.p2.weight.mul_(30.0)
        t.p2.bias.normal_(0.0, 3.0)
    return t


def batch(seed=7):
    gen = torch.Generator().manual_seed(seed)
    env = tsuitate_rl.VecEnv(6, seed=seed, auto_reset=False, planes=STUDENT_PLANES)
    return collect(env, student(), DEV, generator=gen, compact_legal=True, actor_extras=True)


def learner(cfg, seed=3, with_teacher=True):
    n0 = student()
    L = MMDLearner(copy.deepcopy(n0), cfg, DEV, seed=seed)
    L.start_from(n0.state_dict(), n0.state_dict(), 0)
    if with_teacher:
        L.set_teacher(teacher())
    return L


def strip(lg):
    return {k: v for k, v in lg.items() if not k.endswith("_sec")}


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def same_nets(a, b):
    return all(same(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def check_off(bt):
    cfg = make_config("tsuitate", chunk=64, steps=2)
    a, b = learner(cfg, with_teacher=False), learner(cfg)
    la, lb = strip(a.update(dict(bt))), strip(b.update(dict(bt)))
    assert la == lb and "distill_w" not in la and "loss_distill_kl" not in la
    assert same_nets(a.net, b.net)
    assert "distill_t0" not in a.state_dict()
    print("T1 distill=0: 教師を持たせても更新がビット単位で同じで、ログに蒸留の項目が出ない")


def dense_reference(L, bt, rows):
    """密な softmax で書いた蒸留の項（行の平均）: KL(π_生徒 ‖ π_教師) + distill_vf·(v − v_教師)²"""
    counts = bt["legal_counts"].long()
    ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(counts, 0)])
    obs = bt["obs"][rows].float()
    logits, v = L.net(obs)
    with torch.no_grad():
        lt_all, vt = L.teacher(obs[:, :150])  # 教師は先頭 150枚を読む
    tot = 0.0
    for i, r in enumerate(rows.tolist()):
        cols = bt["legal_cols"][ptr[r]:ptr[r + 1]].long()
        ls = torch.log_softmax(logits[i, cols], 0)
        lt = torch.log_softmax(lt_all[i, cols], 0)
        tot = tot + (ls.exp() * (ls - lt)).sum() + L.cfg.distill_vf * (v[i] - vt[i]) ** 2
    return tot / len(rows)


def check_reference(bt):
    n = len(bt["action"])
    cfg = make_config("tsuitate", chunk=4096, steps=1, filter="none", distill=2.0, distill_vf=0.7)
    L = learner(cfg)
    keep = torch.ones(n, dtype=torch.bool)
    z = torch.zeros(n)
    v_act = bt["v_actor"].float()
    rows = torch.arange(n)
    # 方策・価値の行を空にして（重み 0）、蒸留の項だけを取り出す
    st, _ = L.prepare(bt, z, z, v_act, keep, z, keep, z, keep_d=keep)
    for p in L.net.parameters():
        p.grad = None
    loss, stats = L._chunk_loss(st, rows, 1, 1, 0.0, False, True, m_dis=n, w_d=cfg.distill)
    # 磁石の KL は温度 0 で 0、近い方策への KL（kl 係数）は π = μ の頭で値 0 だが勾配は 0 でないので差し引く
    loss.backward()
    g_got = [p.grad.clone() for p in L.net.parameters()]
    for p in L.net.parameters():
        p.grad = None
    st2, _ = L.prepare(bt, z, z, v_act, keep, z, keep, z)
    base, _ = L._chunk_loss(st2, rows, 1, 1, 0.0, False, True)
    base.backward()
    g_base = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in L.net.parameters()]
    for p in L.net.parameters():
        p.grad = None
    ref = cfg.distill * dense_reference(L, bt, rows)
    ref.backward()
    g_ref = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in L.net.parameters()]
    got = float(loss.detach() - base.detach())
    r_ = float(ref.detach())
    assert abs(got - r_) < 1e-4 * max(1.0, abs(r_)), (got, r_)
    for a, b, c in zip(g_got, g_base, g_ref):
        assert torch.allclose(a - b, c, atol=1e-5, rtol=1e-3), float((a - b - c).abs().max())
    assert abs(float(stats[-1]) - n) < 1e-6
    print(f"T2 参照: 蒸留の項 {got:.5f}（密な softmax の参照 {r_:.5f}）と勾配が一致。教師は先頭 150枚を読む")


def check_learns(bt):
    cfg = make_config("tsuitate", chunk=64, steps=2, filter="none", distill=5.0, lr=(3e-3, 0.0, 3e-3, 3e-3))
    L = learner(cfg)
    t0 = copy.deepcopy(L.teacher.state_dict())
    logs = [L.update(dict(bt)) for _ in range(30)]
    kl = [lg["loss_distill_kl"] for lg in logs]
    ag = [lg["distill_agree"] for lg in logs]
    assert kl[-1] < kl[0] * 0.5, kl
    assert ag[-1] > ag[0], ag
    assert all(lg["distill_w"] == 5.0 and lg["rows_distill"] == len(bt["action"]) for lg in logs)
    assert all(same(t0[k], v) for k, v in L.teacher.state_dict().items()), "教師の重みが動いた"
    print(f"T3 同じ batch で30更新: 蒸留の KL {kl[0]:.3f} → {kl[-1]:.3f}、最善手の一致 {ag[0]:.2f} → {ag[-1]:.2f}。"
          "教師は動かない")


def check_schedule(bt):
    cfg = make_config("tsuitate", distill=2.0, distill_decay=(10, 30))
    L = learner(cfg)
    L.mmd_t0 = 100
    got = [L.distill_weight(100 + s) for s in (0, 10, 20, 30, 40)]
    assert got == [2.0, 2.0, 1.0, 0.0, 0.0], got
    L.distill_t0 = 120  # 途中から入れたときはそこから数える
    assert L.distill_weight(125) == 2.0 and L.distill_weight(150) == 0.0
    assert learner(make_config("tsuitate", distill=1.5)).distill_weight(10**6) == 1.5
    # 価値だけを合わせる始めの更新（value_warmup）は蒸留しないので、予定はその後から数える
    # （数えると warmup 4・予定 (2, 4) で蒸留が一度も動かない）
    W = learner(make_config("tsuitate", chunk=64, steps=2, distill=2.0, distill_decay=(2, 4), value_warmup=4))
    assert W.distill_start() == 4
    assert [W.distill_weight(s) for s in (4, 6, 7, 8)] == [2.0, 2.0, 1.0, 0.0]
    W.distill_t0 = 2  # 途中から入れた更新が warmup の中なら warmup の後から
    assert W.distill_start() == 4
    W.distill_t0 = 9
    assert W.distill_start() == 9
    W.distill_t0 = None
    ws = []
    for _ in range(6):
        lg = W.update(dict(bt))
        ws.append((lg["value_only"], lg["distill_w"], "loss_distill_kl" in lg))
    assert ws == [(True, 0.0, False)] * 4 + [(False, 2.0, True)] * 2, ws
    for bad in [(5, 5), (10, 0), (-1, 3), (1, 2, 3)]:
        try:
            make_config("tsuitate", distill=1.0, distill_decay=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"distill_decay {bad} が通った")
    # 終わりの後の更新は、蒸留なしの学習器とビット単位で同じ（教師を通さない・乱数を消費しない）
    cfg_on = make_config("tsuitate", chunk=64, steps=2, distill=1.0, distill_decay=(0, 5), distill_rows=0.5)
    cfg_off = make_config("tsuitate", chunk=64, steps=2)
    a, b = learner(cfg_on), learner(cfg_off, with_teacher=False)
    a.step_count = b.step_count = 5
    la, lb = strip(a.update(dict(bt))), strip(b.update(dict(bt)))
    assert la.pop("distill_w") == 0.0 and la == lb
    assert same_nets(a.net, b.net)
    print("T4 予定: 始めまで一定・終わりで 0。0 の更新は蒸留なしとビット単位で同じ")


def check_reject(bt):
    cfg = make_config("tsuitate", distill=1.0)
    L = learner(cfg, with_teacher=False)
    try:
        L.update(dict(bt))
    except ValueError as e:
        assert "教師" in str(e)
    else:
        raise AssertionError("教師なしで distill > 0 の update が通った")
    small = MMDLearner(PolicyValueNet(8, 1, 150, ["ray_hits"]), cfg, DEV)
    try:
        small.set_teacher(PolicyValueNet(8, 1, STUDENT_PLANES, STUDENT_EXTRAS))
    except ValueError:
        pass
    else:
        raise AssertionError("生徒より入力の多い教師が通った")
    # 価値の蒸留は報酬の単位が 1 のときだけ（教師の価値は ±1 の勝敗の単位という前提）。方策だけの蒸留は通る
    try:
        learner(cfg).update(dict(bt), reward_scale=2.0)
    except ValueError as e:
        assert "distill_vf" in str(e)
    else:
        raise AssertionError("reward_scale 2 で価値の蒸留が通った")
    lg = learner(make_config("tsuitate", chunk=64, steps=2, distill=1.0, distill_vf=0.0)).update(dict(bt), reward_scale=2.0)
    assert lg["distill_w"] == 1.0 and "loss_distill_kl" in lg
    print("T5 止まる: 教師なしの distill > 0・生徒より入力の多い教師・reward_scale ≠ 1 での価値の蒸留")


def check_resume():
    batches = [batch(seed=20 + i) for i in range(4)]
    cfg = make_config("tsuitate", chunk=64, steps=2, distill=1.0, distill_rows=0.5, distill_decay=(1, 3))
    a = learner(cfg)
    logs_a = [strip(a.update(dict(x))) for x in batches]
    b = learner(cfg)
    logs_b = [strip(b.update(dict(x))) for x in batches[:2]]
    buf = io.BytesIO()
    torch.save(b.state_dict(), buf)
    buf.seek(0)
    c = MMDLearner(student(seed=9), cfg, DEV, seed=99)
    c.load_state_dict(torch.load(buf, map_location="cpu"))
    c.set_teacher(teacher())
    logs_b += [strip(c.update(dict(x))) for x in batches[2:]]
    assert logs_a == logs_b, [k for k in logs_a[-1] if logs_a[-1][k] != logs_b[-1].get(k)]
    assert same_nets(a.net, c.net)
    assert [lg["distill_w"] for lg in logs_a] == [1.0, 1.0, 0.5, 0.0]
    old = dict(MMDConfig().__dict__)
    for k in ("distill", "distill_vf", "distill_rows", "distill_decay", "distill_teacher"):
        del old[k]
    assert cfg_diff(old, MMDConfig()) == {}
    # 途中から蒸留を入れたら、その更新から予定を数える
    d = learner(make_config("tsuitate", chunk=64, steps=2), with_teacher=False)
    d.step_count = 50
    d.apply_cfg(cfg)
    assert d.distill_t0 == 50 and d.distill_weight() == 1.0 and d.distill_weight(52) == 0.5
    print("T6 再開: 4更新を続けたものと 2更新→保存→読み込み→2更新が一致（予定 1, 1, 0.5, 0）。古い checkpoint の設定は差に"
          "ならない。途中から入れた蒸留はその更新から数える")


def run_train(out, *extra, algo="mmd"):
    cmd = [sys.executable, str(TRAIN), "--algo", algo, "--init", "none", "--anchor", "none", "--batch", "4",
           "--steps", "2", "--channels", "16", "--blocks", "1", "--planes", str(STUDENT_PLANES), "--opp-board-planes",
           "--compact-legal", "--eval-every", "0", "--export-every", "2", "--checkpoint-every", "2", "--out", str(out),
           "--threads", "2", "--device", "cpu", *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


def logs(path):
    return [json.loads(line) for line in open(path / "log.jsonl") if line.strip()]


def check_train(tmp):
    t_path = tmp / "teacher.bin"
    write_weights(teacher(), t_path)
    t2_path = tmp / "teacher2.bin"
    write_weights(teacher(seed=6), t2_path)
    r = run_train(tmp / "ok", "--distill-teacher", str(t_path), "--distill-decay", "1:3", "--aux-class", "0.5",
                  "--aux-escape")
    assert r.returncode == 0, r.stderr[-1500:]
    recs = [x for x in logs(tmp / "ok") if "distill_w" in x]
    assert [x["distill_w"] for x in recs] == [1.0, 1.0] and all("loss_distill_kl" in x for x in recs), recs
    ck = torch.load(tmp / "ok" / "checkpoint.pt", map_location="cpu")
    assert ck["cfg"]["distill"] == 1.0 and len(ck["cfg"]["distill_teacher"]) == 16
    # 再開（予定の終わり 3 を過ぎたら教師を通さない）
    r = run_train(tmp / "ok", "--distill-teacher", str(t_path), "--distill-decay", "1:3", "--aux-class", "0.5",
                  "--aux-escape", "--steps", "4")
    assert r.returncode == 0, r.stderr[-1500:]
    recs = [x for x in logs(tmp / "ok") if "distill_w" in x]
    assert [x["distill_w"] for x in recs] == [1.0, 1.0, 0.5, 0.0], [x["distill_w"] for x in recs]
    assert "loss_distill_kl" not in recs[-1]
    # 別の教師で再開すると止まる
    r = run_train(tmp / "ok", "--distill-teacher", str(t2_path), "--distill-decay", "1:3", "--aux-class", "0.5",
                  "--aux-escape", "--steps", "6")
    assert r.returncode != 0 and "distill_teacher" in r.stderr, r.stderr[-500:]
    # --override-config を付ければ教師の差し替えも通る（ほかの設定と同じ扱い。上書きした項目と今の重みが出る）
    r = run_train(tmp / "ok", "--distill-teacher", str(t2_path), "--distill-decay", "1:3", "--aux-class", "0.5",
                  "--aux-escape", "--steps", "6", "--override-config")
    assert r.returncode == 0, r.stderr[-1500:]
    assert "distill_teacher" in r.stdout and "以後は蒸留しない" in r.stdout, r.stdout[-800:]
    # 教師なしの蒸留のフラグは R-NaD でも止まる（黙って蒸留なしで始めない）
    r = run_train(tmp / "rej3", "--distill", "1", "--distill-decay", "2:4", algo="rnad")
    assert r.returncode != 0 and "--algo mmd のときだけ" in r.stderr, r.stderr[-500:]
    for i, extra in enumerate([["--fast-collect", "py"], ["--pipeline"]]):
        r = run_train(tmp / f"fast{i}", "--distill-teacher", str(t_path), "--distill-rows", "0.5", *extra)
        assert r.returncode == 0, (extra, r.stderr[-1500:])
        assert all("loss_distill_kl" in x for x in logs(tmp / f"fast{i}") if "distill_w" in x), extra
    r = run_train(tmp / "rej", "--distill-teacher", str(t_path), algo="rnad")
    assert r.returncode != 0 and "--algo mmd のときだけ" in r.stderr, r.stderr[-500:]
    r = run_train(tmp / "rej2", "--distill", "1")
    assert r.returncode != 0 and "--distill-teacher と一緒に" in r.stderr, r.stderr[-500:]
    print("T7 train_rnad.py: --distill-teacher で回り（再開も、予定の終わりの後は教師を通さない）、ログと checkpoint に残る。"
          "--fast-collect・--pipeline でも回る。R-NaD・教師なしの --distill・別の教師での再開は止まる")


if __name__ == "__main__":
    torch.set_num_threads(2)
    bt = batch()
    check_off(bt)
    check_reference(bt)
    check_learns(bt)
    check_schedule(bt)
    check_reject(bt)
    check_resume()
    with tempfile.TemporaryDirectory() as d:
        check_train(pathlib.Path(d))
