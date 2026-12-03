"""checkpoint の幹に残差ブロックを足して深くする（同じ関数のまま学習を続ける）。

    .venv/bin/python rnad/deepen_blocks.py <元の checkpoint.pt> <出力の checkpoint.pt> --blocks 10 [--at end|spread] [--seed 0]

**目的**: 学習が横ばいになった run の上限が深さで伸びるかを、ゼロから回し直さずに確かめる（2026-12-03）。
元の run を同じ step から2本に分け、片方だけ深くして同じ引数で続ければ、違いは深さだけになる。

足したブロックは**恒等写像**で始まる: `ResBlock` は relu(x + b2(c2(relu(b1(c1(x)))))) で、2つ目の BatchNorm の
重み（γ）と bias（β）を 0 にすると枝の出力が 0 になり、入力 x は前の ReLU の出力（≥ 0）なので relu(x) = x。
BatchNorm が学習モードでも評価モードでも成り立つ（γ = β = 0 なら正規化の値によらず 0）。
c1・c2・b1 は乱数初期化（`nn.Conv2d` の既定）で、最初は γ にだけ勾配が来る（zero-init residual と同じ）。

- 置く場所: `end` = 既存のブロックの後ろ（既定）/ `spread` = 既存のブロックの間へなるべく均等に
- R-NaD（net / target / prev / prev_）・MMD（net / target / magnet_net）・模倣学習（state_dict）の checkpoint を読める。
  足すブロックの乱数初期値はどのネットにも同じものを入れる（ターゲットが現在のネットと同じ点から動くように）
- optimizer（Adam）の状態は param の番号を付け替える（番号は `net.parameters()` の順 = 幹のブロックの後ろの方策・価値の頭は
  ずれる）。足したブロックの exp_avg は 0、exp_avg_sq は**同じ位置の既存のブロック（`end` は最後のブロック、`spread` は直前の
  ブロック）の同じ param の値**を写す（0 にすると bias 補正後の歩幅が最初の数百更新で大きくなる。widen_planes.py と同じ考え）。
  step は元の値のまま
- 補助ヘッド（aux / aux_esc）は幹の出力を読むだけで、幹の関数が変わらないのでそのまま
- ネットの形（`config["blocks"]`）以外の設定・step・乱数は元のまま

**続け方**: 出力を新しい `--out` のディレクトリに `checkpoint.pt` として置き、元の run と同じ引数で `train_rnad.py` を回す
（再開はネットの形を checkpoint から作るので `--blocks` は要らない）。元の `--out` に置かないこと: `extra_ema.pt` や
`tail_avg.pt` は元の形のまま残っていて読めない。
"""

import argparse
import pathlib
import re
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model import PolicyValueNet, ResBlock  # noqa: E402

NETS = ("net", "target", "prev", "prev_", "magnet_net", "state_dict")
BLOCK_KEY = re.compile(r"^blocks\.(\d+)\.(.+)$")


def block_order(old: int, new: int, at: str) -> list:
    """深くした後の各ブロックの出どころ: 元の番号（int）か、None = 足したブロック。
    `spread` は足すブロックを元のブロックの間へなるべく均等に（先頭の前には置かない。stem の直後は元のブロック）"""
    if new <= old:
        raise ValueError(f"ブロック数 {old} → {new} は深くする向きではない")
    add = new - old
    if at == "end":
        return list(range(old)) + [None] * add
    if at == "spread":
        order = []
        placed = 0
        for i in range(old):
            order.append(i)
            # 元のブロック i の後ろまでに置くべき数（全体を old 等分した位置）
            want = (add * (i + 1)) // old
            order.extend([None] * (want - placed))
            placed = want
        return order
    raise ValueError(f"置く場所 {at!r} は end / spread のどちらか")


def fresh_block(channels: int, seed: int) -> dict:
    """恒等写像で始まるブロックの state_dict（2つ目の BatchNorm の γ・β が 0）"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        b = ResBlock(channels)
    with torch.no_grad():
        b.b2.weight.zero_()
        b.b2.bias.zero_()
    return {k: v.detach().clone() for k, v in b.state_dict().items()}


def deepen_state_dict(sd: dict, order: list, fresh: list) -> dict:
    """ネット1つの state_dict の `blocks.<i>.` を並べ直し、足したブロックを入れる。`fresh` は足すブロックの state_dict の列"""
    out = {}
    blocks = {}
    for k, v in sd.items():
        m = BLOCK_KEY.match(k)
        if m:
            blocks.setdefault(int(m.group(1)), {})[m.group(2)] = v
    added = iter(fresh)
    new_blocks = []
    for src in order:
        new_blocks.append(blocks[src] if src is not None else next(added))
    # state_dict のキーの順（= モジュールの登録順）を保つ: blocks の前・blocks・blocks の後ろ
    done = False
    for k, v in sd.items():
        if BLOCK_KEY.match(k):
            if not done:
                for i, b in enumerate(new_blocks):
                    for name, t in b.items():
                        out[f"blocks.{i}.{name}"] = t.to(dtype=v.dtype if t.is_floating_point() else t.dtype,
                                                          device=v.device).clone()
                done = True
            continue
        out[k] = v
    return out


def param_names(config: dict) -> list:
    """`net.parameters()` の順の名前（optimizer の状態の番号はこの順）"""
    with torch.random.fork_rng(devices=[]):
        net = PolicyValueNet.from_config(config)
    return [n for n, _ in net.named_parameters()]


def deepen_opt(opt: dict, old_names: list, new_names: list, order: list) -> dict:
    """Adam の state_dict の番号を付け替え、足したブロックの状態を作る"""
    if len(opt.get("param_groups", ())) != 1:
        raise ValueError(f"param_groups が1つでない optimizer（{len(opt.get('param_groups', ()))}）は扱わない")
    if opt["param_groups"][0]["params"] != list(range(len(old_names))):
        raise ValueError("optimizer の param の数がネットと合わない")
    old_idx = {n: i for i, n in enumerate(old_names)}
    state = opt.get("state", {})
    # 新しいブロック番号 → 状態を写すブロック（元の番号）
    copy_from = {}
    last = None
    for i, src in enumerate(order):
        if src is not None:
            last = src
        else:
            copy_from[i] = last if last is not None else 0
    new_state = {}
    for j, name in enumerate(new_names):
        m = BLOCK_KEY.match(name)
        if m:
            bi, rest = int(m.group(1)), m.group(2)
            src = order[bi]
            if src is None:
                st = state.get(old_idx[f"blocks.{copy_from[bi]}.{rest}"])
                if st is None:
                    continue
                st = dict(st)
                st["exp_avg"] = torch.zeros_like(st["exp_avg"])
                st["exp_avg_sq"] = st["exp_avg_sq"].clone()
                if "step" in st and torch.is_tensor(st["step"]):
                    st["step"] = st["step"].clone()
                new_state[j] = st
                continue
            name = f"blocks.{src}.{rest}"
        st = state.get(old_idx[name])
        if st is not None:
            new_state[j] = st
    group = dict(opt["param_groups"][0])
    group["params"] = list(range(len(new_names)))
    return {**opt, "state": new_state, "param_groups": [group]}


def deepen_checkpoint(ck: dict, blocks: int, at: str = "end", seed: int = 0) -> dict:
    cfg = ck["config"]
    old = cfg["blocks"]
    order = block_order(old, blocks, at)
    n_add = blocks - old
    fresh = [fresh_block(cfg["channels"], seed + i) for i in range(n_add)]
    nets = [n for n in NETS if n in ck]
    if not nets:
        raise ValueError(f"ネットの重みが無い（{sorted(ck)}）")
    ck = dict(ck)
    for name in nets:
        ck[name] = deepen_state_dict(ck[name], order, fresh)
    new_cfg = {**cfg, "blocks": blocks}
    if ck.get("opt") is not None:
        ck["opt"] = deepen_opt(ck["opt"], param_names(cfg), param_names(new_cfg), order)
    ck["config"] = new_cfg
    ck["deepened_from"] = {"blocks": old, "at": at, "seed": seed, "order": order}
    return ck


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--blocks", type=int, required=True, help="深くした後のブロック数（今より大きく）")
    ap.add_argument("--at", choices=["end", "spread"], default="end",
                    help="足すブロックを置く場所: end = 既存の後ろ / spread = 既存の間へ均等に")
    ap.add_argument("--seed", type=int, default=0, help="足すブロックの c1・c2 の乱数初期値")
    args = ap.parse_args()
    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    out = deepen_checkpoint(ck, args.blocks, args.at, args.seed)
    pathlib.Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.dst)
    order = "".join("o" if s is not None else "+" for s in out["deepened_from"]["order"])
    print(f"{args.src} → {args.dst}: ブロック {ck['config']['blocks']} → {args.blocks}（{order}、o = 元・+ = 足した）、"
          f"step {out.get('step')}")


if __name__ == "__main__":
    main()
