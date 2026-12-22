"""真実の盤面も見る価値ネットの見切り（truth_critic.py）の検査。tsuitate_rl が要る。

    .venv/bin/python rnad/tests/test_truth_critic.py

- 始めた時点の critic は、どの腕も固定したネットの価値と一致する（足す入力は 0 から）
- 相手の直近の観測の行は同じ局の相手側の行で、180度回すと真実の相手駒とほぼ重なる（その後の相手の1手で動く分だけずれる）
- 真実の入力は critic だけに入り、固定したネットの重みは学習で動かない
- 真実でしか分からない目標を、truth は学習できて obs はできない
- 勾配の集計は、素直に全局の勾配を並べて計算した値と一致し、同じ A なら有効 SNR の比は 1
- 途中で止めて続けても、通しで回したのと同じ重みになる。設定を変えて続けようとすると止まる
"""

import argparse
import pathlib
import sys
import tempfile

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import truth_critic as tc  # noqa: E402
from export_weights import fingerprint, write  # noqa: E402
from model import PolicyValueNet  # noqa: E402

DEV = torch.device("cpu")


def net():
    torch.manual_seed(0)
    return PolicyValueNet(8, 1).eval().requires_grad_(False)


def trainable(critic):
    critic.net.requires_grad_(True)
    return critic


NET = net()
BATCH = tc.collect_games(NET, 12, 5, {}, DEV)


def check_starts_equal():
    for arm in tc.ARMS:
        v = tc.values(tc.Critic(NET, arm).eval(), BATCH, DEV, chunk=500)
        assert (v - BATCH["v_actor"]).abs().max() < 2e-3, arm  # 記録の観測は fp16


def check_opponent_row():
    j, b, t = BATCH["opp_row"], BATCH["b"], BATCH["t"]
    side = BATCH["player"][t, b]
    ok = j >= 0
    assert (b[j[ok]] == b[ok]).all() and (side[j[ok]] == 1 - side[ok]).all() and (t[j[ok]] < t[ok]).all()
    assert not ok[t == 0].any() and ok.float().mean() > 0.9
    rows = torch.arange(len(b))
    _, ex = tc.critic_input(BATCH, rows, "full", DEV)
    assert ex.shape[1] == tc.TRUTH_PLANES + NET.config["planes"]
    truth, opp = ex[:, :tc.TRUTH_PLANES], ex[:, tc.TRUTH_PLANES:]
    assert (truth.sum(1).flatten(1) == (BATCH["truth"] > 0)).all()
    # 相手の観測の先頭14枚は相手自身の駒。相手の手は1手なので、食い違うのは高々 元のマスと先のマス
    diff = (opp[:, :14].sum(1) != truth.sum(1)).flatten(1).sum(1)
    assert (diff[ok] <= 2).all(), diff[ok].max()
    assert (opp[~ok] == 0).all()


def check_learns_from_truth_only():
    """目標 = 真実の相手駒だけで決まる値（右側の4筋と左側の4筋のどちらに相手の駒が多いか）。学習に使っていない局で、
    truth は obs より誤差がはっきり小さい"""
    batch = tc.collect_games(NET, 80, 6, {}, DEV)  # 局が少ないと局を丸暗記して差が見えない
    m = (batch["truth"].view(-1, 9, 9) > 0).float()
    target = torch.tanh((m[..., :4].sum((1, 2)) - m[..., 5:].sum((1, 2))) / 2)
    train, held = batch["b"] < 64, batch["b"] >= 64
    left = {}
    for arm in ("obs", "truth"):
        torch.manual_seed(0)
        c = trainable(tc.Critic(NET, arm).eval())
        opt = torch.optim.Adam([p for p in c.parameters() if p.requires_grad], lr=5e-3)
        rows = train.nonzero().squeeze(1)
        for _ in range(200):
            mb = rows[torch.randperm(len(rows))[:256]]
            opt.zero_grad()
            ((c(*tc.critic_input(batch, mb, arm, DEV)) - target[mb]) ** 2).mean().backward()
            opt.step()
        rows = held.nonzero().squeeze(1)
        with torch.no_grad():
            left[arm] = float(((c(*tc.critic_input(batch, rows, arm, DEV)) - target[rows]) ** 2).mean())
    assert left["truth"] < 0.5 * left["obs"], left


def check_grad_stats():
    names, P, N, K = ["base", "mc", "x"], 7, 24, 4
    torch.manual_seed(3)
    g = torch.randn(N, 1, P) + torch.linspace(1, 2, P) + 0.3 * torch.randn(N, 3, P)
    st = tc.GradStats(names, P, K)
    for h in g:
        st.add(h)
    rep = st.report()
    d = g.double()
    tr = d.var(0).sum(-1)
    s = d.sum(0)
    U = (s @ s.T - torch.einsum("nap,nbp->ab", d, d)) / (N * (N - 1))
    ratio = (U[2, 1] / U[0, 1]) ** 2 / (tr[2] / tr[0])
    assert abs(rep["x"]["trSigma"] - float(tr[2])) < 1e-4 and abs(rep["x"]["G2"] - float(U[2, 2])) < 1e-4
    assert abs(rep["x"]["snr_ratio"] - float(ratio)) < 1e-4
    assert rep["x"]["snr_ratio_lo"] < rep["x"]["snr_ratio"] < rep["x"]["snr_ratio_hi"]
    assert abs(rep["x"]["tr_ratio"] - float(tr[2] / tr[0])) < 1e-4
    assert abs(rep["base"]["snr_ratio"] - 1) < 1e-9 and abs(rep["base"]["tr_ratio"] - 1) < 1e-9


def check_game_gradients():
    """局ごとの勾配の和 = 全行をまとめて求めた −Σ A·log π(a) の勾配"""
    n = net()
    ps = tc.policy_params(n)
    for p in ps:
        p.requires_grad_(True)
    adv = torch.randn(len(BATCH["action"]))
    st = tc.GradStats(["base"], sum(p.numel() for p in ps), 2)
    tc.game_gradients(n, BATCH, [adv], 10 ** 9, DEV, st)
    rows = torch.arange(len(adv))
    idx, pmask, apos = tc.pack_csr(BATCH["legal_cols"], BATCH["legal_counts"], BATCH["action"])
    lp = tc.legal_log_policy(n(BATCH["obs"].float())[0].gather(1, idx), pmask)[rows, apos]
    want = torch.cat([x.flatten() for x in torch.autograd.grad(-(adv * lp).sum(), ps)])
    got = st.S.sum((0, 1))
    assert st.count == 12 and (got - want).norm() < 1e-3 * want.norm()


def check_judge():
    def res(*arms):
        r = {"mse": {}, "grad": {}}
        for name, (gain, vs, noise, lo) in zip(tc.JUDGED, arms):
            r["mse"][name] = {"gain": (gain, lo, 1), "gain_vs_obs": (vs, lo, 1)}
            if noise:
                r["grad"][name] = {"tr_ratio": noise}
        return r
    good = (.05, .05, .9, .01)
    bads = ((.03, .05, .9, .01), (.05, .03, .9, .01), (.05, .05, 1.1, .01), (.05, .05, .9, -.01))
    for bad in bads:
        assert tc.judge(res(bad, bad))[1] == "stop", bad
        assert tc.judge(res(good, bad))[1] == tc.judge(res(bad, good))[1] == "go", bad
    unmeasured = (.05, .05, None, .01)
    assert tc.judge(res(bads[0], unmeasured))[1] == "undecided"  # 雑音を測っていない
    assert tc.judge(res(bads[0], (.01, .05, None, .01)))[1] == "stop"  # 二乗誤差だけで落ちる


def check_resume():
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        w = d / "net.bin"
        write(net(), w)
        before = fingerprint(w)

        def run(out, *extra):
            tc.main(["--weights", str(w), "--out", str(d / out), "--games", "4", "--steps", "2", "--epochs", "1",
                     "--eval-games", "8", "--grad-games", "8", "--blocks", "4", "--save-every", "1", "--device", "cpu", *extra])
            return torch.load(d / out / "checkpoint.pt", weights_only=True)

        a = run("a", "--rounds", "2")
        # 1回目の保存の直後に落ちたところから続ける
        real, calls = tc.collect_games, []

        def crash(*x):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real(*x)

        tc.collect_games = crash
        try:
            run("b", "--rounds", "2")
            raise AssertionError("止まるはず")
        except KeyboardInterrupt:
            pass
        finally:
            tc.collect_games = real
        b = run("b", "--rounds", "2")
        assert a["round"] == b["round"] == 2
        for arm in tc.ARMS:
            for k, x in a["critics"][arm].items():
                assert torch.equal(x, b["critics"][arm][k]), (arm, k)
        assert (d / "a" / "result.json").exists() and (d / "a" / "report.md").exists()
        assert fingerprint(w) == before
        moved = a["critics"]["obs"]["net.v_fc2.weight"] - net().state_dict()["v_fc2.weight"]
        assert moved.abs().max() > 0
        assert torch.equal(a["critics"]["obs"]["net.p2.weight"], net().state_dict()["p2.weight"])
        try:
            run("a", "--rounds", "2", "--lr", "1e-3")
            raise AssertionError("設定が違うのに続いた")
        except SystemExit:
            pass


CHECKS = {k[6:]: f for k, f in list(globals().items()) if k.startswith("check_")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="回す検査（省くと全部）")
    for k in ap.parse_args().names or CHECKS:
        CHECKS[k]()
        print(f"ok {k}")
