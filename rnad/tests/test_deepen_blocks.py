"""幹に残差ブロックを足す（deepen_blocks.py）の検査。tsuitate_rl は要らない。

    .venv/bin/python rnad/tests/test_deepen_blocks.py

- 深くした checkpoint のネット（R-NaD の4つ・MMD の3つ）は、評価モードでも学習モードでも元と同じ出力
- 元のブロックの重みは同じ順で残り、足したブロックは end / spread の位置に入る
- optimizer の状態は番号が付け替わって読み込め、元の param の状態は同じ値、足した param は exp_avg 0・exp_avg_sq は写し
- 深くした後も更新でき、足したブロックの γ が動き始める
- 浅くする・同じ数の指定は止める
"""

import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from deepen_blocks import block_order, deepen_checkpoint, param_names  # noqa: E402
from mmd import MMDLearner, make_config  # noqa: E402
from model import NUM_PLANES_DEDUCED, PolicyValueNet  # noqa: E402
from rnad import RNaDConfig, RNaDLearner  # noqa: E402

DEV = torch.device("cpu")
CFG = RNaDConfig(eta=0.2, beta=16.0, lr=2e-4, schedule_sizes=(200,), schedule_repeats=(1,))
P = NUM_PLANES_DEDUCED


def step(learner, seed=0):
    torch.manual_seed(seed)
    x = torch.rand(4, P, 9, 9)
    logits, v = learner.net(x)
    learner.opt.zero_grad()
    (logits.square().mean() + v.square().mean()).backward()
    learner.opt.step()


def same_outputs(a, b, what):
    torch.manual_seed(5)
    x = torch.rand(16, P, 9, 9) * 2
    for mode in ("eval", "train"):
        getattr(a, mode)()
        getattr(b, mode)()
        with torch.no_grad():
            la, va = a(x)
            lb, vb = b(x)
        assert torch.allclose(la, lb, atol=1e-5) and torch.allclose(va, vb, atol=1e-6), f"{what} {mode}"


def check_order():
    assert block_order(6, 8, "end") == [0, 1, 2, 3, 4, 5, None, None]
    assert block_order(6, 10, "spread") == [0, 1, None, 2, None, 3, 4, None, 5, None]
    assert block_order(2, 3, "spread") == [0, 1, None]
    for bad in ((6, 6), (6, 4)):
        try:
            block_order(*bad, "end")
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} を通した")


def check_learner(make, nets, at):
    torch.manual_seed(0)
    base = make(PolicyValueNet(8, 3, P))
    for s in range(3):
        step(base, seed=s)
    ck = base.state_dict()
    deep = deepen_checkpoint(ck, 5, at)
    assert deep["config"]["blocks"] == 5 and ck["config"]["blocks"] == 3
    other = make(PolicyValueNet.from_config(deep["config"]))
    other.load_state_dict(deep)
    for name in nets:
        same_outputs(getattr(base, name), getattr(other, name), f"{at} {name}")
    # 元のブロックの重みが置いた位置に残る
    order = deep["deepened_from"]["order"]
    for i, src in enumerate(order):
        w = other.net.blocks[i].c1.weight
        if src is not None:
            assert torch.equal(w, base.net.blocks[src].c1.weight), (at, i)
        else:
            assert torch.equal(other.net.blocks[i].b2.weight, torch.zeros_like(w[:, 0, 0, 0]))
    # 足したブロックはネットの間で同じ初期値
    for i, src in enumerate(order):
        if src is None:
            for name in nets[1:]:
                assert torch.equal(getattr(other, name).blocks[i].c1.weight, other.net.blocks[i].c1.weight)
    # Adam の状態: 元の param は同じ値、足した param は exp_avg 0
    old_names, new_names = param_names(ck["config"]), param_names(deep["config"])
    st_old, st_new = base.opt.state_dict()["state"], other.opt.state_dict()["state"]
    assert len(st_new) == len(new_names)
    for j, n in enumerate(new_names):
        if n.startswith("blocks."):
            bi, rest = n.split(".", 2)[1:]
            src = order[int(bi)]
            if src is None:
                assert torch.equal(st_new[j]["exp_avg"], torch.zeros_like(st_new[j]["exp_avg"])), n
                assert (st_new[j]["exp_avg_sq"] >= 0).all() and st_new[j]["exp_avg_sq"].sum() > 0, n
                continue
            n = f"blocks.{src}.{rest}"
        i = old_names.index(n)
        assert torch.equal(st_new[j]["exp_avg_sq"], st_old[i]["exp_avg_sq"]), n
    # 深くした後も更新でき、足したブロックの γ が動く
    step(other, seed=9)
    added = [i for i, s in enumerate(order) if s is None]
    assert any(other.net.blocks[i].b2.weight.abs().sum() > 0 for i in added)


def main():
    check_order()
    for at in ("end", "spread"):
        check_learner(lambda net: RNaDLearner(net, CFG, DEV), ("net", "target", "prev", "prev_"), at)
        check_learner(lambda net: MMDLearner(net, make_config(), DEV), ("net", "target", "magnet_net"), at)
    # Adam の状態が空（--init から始めたばかり）でも深くできる
    empty = MMDLearner(PolicyValueNet(8, 2, P), make_config(), DEV).state_dict()
    assert deepen_checkpoint(empty, 4)["config"]["blocks"] == 4
    print("ok")


if __name__ == "__main__":
    main()
