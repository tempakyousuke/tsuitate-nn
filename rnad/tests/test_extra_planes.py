"""エンコーダ v3 以降の入力プレーンの組（`model.EXTRA_PLANES`、`--opp-hand-planes` / `--opp-foul-planes` /
`--king-foul-planes` / v5 の `--lost-fresh-planes` / `--lost-role-planes` / `--cap-role-planes` / `--pawn-file-planes`）の検査。

    .venv/bin/python rnad/tests/test_extra_planes.py

- 組の並びが tsuitate-bot の `rl::encode::EXTRA_PLANE_GROUPS` と同じ（tsuitate_rl が入っていれば照合する）
- 使わない組は入力を読まない: 値を変えても出力が変わらず、stem のその列に勾配が来ず 0 のまま
- v2 → v3 / v4 / v5 に広げた checkpoint（R-NaD・MMD）は、組の選び方によらず元と同じ関数。optimizer の状態も読める
- v3 の checkpoint に組を後から足しても（v4 の組なら 102枚、v5 の組なら 124枚へ広げても）同じ関数で、足した列の
  2次モーメントは入れ直される。外す・何も変えない指定と、後の版の組を前の版のネットに入れる指定は止める
- 書き出した重みは使わない組の列が 0 で、読み戻すと組の選び方も戻る
- 学習のフラグ（train_rnad.with_extras）: 足りない組は足し（組が入る版まで広げ）、外すのと v1 からは止める
- フラグの名前（`widen_planes.EXTRA_FLAGS`）は組の全部を1つずつ指す
"""

import argparse
import pathlib
import sys
import tempfile

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from export_weights import read as read_weights  # noqa: E402
from export_weights import write as write_weights  # noqa: E402
from mmd import MMDLearner, make_config  # noqa: E402
from model import (DROPPABLE_PLANES, EXTRA_PLANES, REPLACES, NUM_PLANES, NUM_PLANES_DEDUCED, NUM_PLANES_V3,  # noqa: E402
                   NUM_PLANES_V4, NUM_PLANES_V5, NUM_PLANES_V6, NUM_PLANES_V7, NUM_PLANES_V8, NUM_PLANES_V9, NUM_PLANES_V10,
                   NUM_PLANES_V11, NUM_PLANES_V12, PolicyValueNet,
                   planes_for,
                   unused_planes)
from rnad import RNaDConfig, RNaDLearner  # noqa: E402
from widen_planes import EXTRA_FLAGS, add_extra_flags, extras_from_args, widen_checkpoint  # noqa: E402

DEV = torch.device("cpu")
CFG = RNaDConfig(eta=0.2, beta=16.0, lr=2e-4, schedule_sizes=(200,), schedule_repeats=(1,))
V12_GROUPS = ["empty_fresh", "seen_fresh", "check_resolve"]
V11_GROUPS = ["move_fouls", "carried_block"]
V10_GROUPS = ["king_free", "opp_seq", "king_tight9"]
V9_GROUPS = ["checkers8", "checker_memo8", "king_tight6", "hand_total"]
V8_GROUPS = ["drop_fouls", "king_tight4", "home_knights", "opp_board"]
V7_GROUPS = ["ray_hits"]
V6_GROUPS = ["king_tight", "check_clock", "checker_memo", "own_attacks", "king_lines", "opp_counts", "exposed"]
# (プレーン数, 使う組)
CHOICES = [
    (NUM_PLANES_V3, []), (NUM_PLANES_V3, ["opp_hand"]), (NUM_PLANES_V3, ["opp_fouls"]),
    (NUM_PLANES_V3, ["opp_fouls", "opp_hand"]),
    (NUM_PLANES_V4, []), (NUM_PLANES_V4, ["king_fouls"]), (NUM_PLANES_V4, ["king_fouls", "opp_hand"]),
    (NUM_PLANES_V4, ["king_fouls", "opp_fouls", "opp_hand"]),
    (NUM_PLANES_V5, []), (NUM_PLANES_V5, ["lost_fresh"]), (NUM_PLANES_V5, ["lost_roles"]), (NUM_PLANES_V5, ["cap_roles"]),
    (NUM_PLANES_V5, ["pawn_files"]), (NUM_PLANES_V5, ["cap_roles", "king_fouls", "lost_roles", "opp_hand"]),
    (NUM_PLANES_V5, sorted(set(EXTRA_PLANES) - set(V6_GROUPS) - set(V7_GROUPS) - set(V8_GROUPS) - set(V9_GROUPS)
                           - set(V10_GROUPS) - set(V11_GROUPS) - set(V12_GROUPS))),
    (NUM_PLANES_V6, []), (NUM_PLANES_V6, ["king_tight"]), (NUM_PLANES_V6, ["check_clock", "own_attacks"]),
    (NUM_PLANES_V6, ["checker_memo", "king_lines", "opp_hand", "pawn_files"]), (NUM_PLANES_V6, ["opp_counts"]), (NUM_PLANES_V6, ["exposed"]),
    (NUM_PLANES_V6, sorted(set(EXTRA_PLANES) - set(V7_GROUPS) - set(V8_GROUPS) - set(V9_GROUPS) - set(V10_GROUPS) - set(V11_GROUPS) - set(V12_GROUPS))),
    (NUM_PLANES_V7, []), (NUM_PLANES_V7, ["ray_hits"]), (NUM_PLANES_V7, ["king_tight", "ray_hits"]),
    (NUM_PLANES_V7, sorted(set(EXTRA_PLANES) - set(V8_GROUPS) - set(V9_GROUPS) - set(V10_GROUPS) - set(V11_GROUPS) - set(V12_GROUPS))),
    (NUM_PLANES_V8, []), (NUM_PLANES_V8, ["drop_fouls"]), (NUM_PLANES_V8, ["drop_fouls", "king_tight", "ray_hits"]),
    (NUM_PLANES_V8, ["king_tight4"]), (NUM_PLANES_V8, ["drop_fouls", "king_tight4", "ray_hits"]),
    (NUM_PLANES_V8, ["home_knights"]), (NUM_PLANES_V8, ["opp_board"]),
    (NUM_PLANES_V8, sorted(set(EXTRA_PLANES) - set(V9_GROUPS) - set(V10_GROUPS) - set(V11_GROUPS) - set(V12_GROUPS))),
    (NUM_PLANES_V9, []), (NUM_PLANES_V9, ["checkers8"]), (NUM_PLANES_V9, ["checker_memo8"]),
    (NUM_PLANES_V9, ["checker_memo", "checker_memo8"]), (NUM_PLANES_V9, ["king_tight6"]),
    (NUM_PLANES_V9, ["king_tight", "king_tight4", "king_tight6"]), (NUM_PLANES_V9, ["hand_total", "opp_board"]),
    (NUM_PLANES_V9, sorted(set(EXTRA_PLANES) - set(V10_GROUPS) - set(V11_GROUPS) - set(V12_GROUPS))),
    (NUM_PLANES_V10, []), (NUM_PLANES_V10, ["king_free"]), (NUM_PLANES_V10, ["opp_seq"]),
    (NUM_PLANES_V10, ["king_free", "king_tight6", "opp_counts"]), (NUM_PLANES_V10, ["king_tight9"]),
    (NUM_PLANES_V10, ["king_tight", "king_tight4", "king_tight6", "king_tight9"]),
    (NUM_PLANES_V10, sorted(set(EXTRA_PLANES) - set(V11_GROUPS) - set(V12_GROUPS))),
    (NUM_PLANES_V11, []), (NUM_PLANES_V11, ["move_fouls"]), (NUM_PLANES_V11, ["carried_block"]),
    (NUM_PLANES_V11, ["carried_block", "king_tight9", "move_fouls"]),
    (NUM_PLANES_V11, sorted(set(EXTRA_PLANES) - set(V12_GROUPS))),
    (NUM_PLANES_V12, []), (NUM_PLANES_V12, ["empty_fresh"]), (NUM_PLANES_V12, ["seen_fresh"]), (NUM_PLANES_V12, ["check_resolve"]),
    (NUM_PLANES_V12, ["check_resolve", "checkers8", "empty_fresh", "seen_fresh"]),
    (NUM_PLANES_V12, sorted(EXTRA_PLANES)),
]
V5_GROUPS = ["lost_fresh", "lost_roles", "cap_roles", "pawn_files"]


def span(name):
    s, n = EXTRA_PLANES[name]
    return list(range(s, s + n))


KING_WIDE, KING_TIGHT = DROPPABLE_PLANES["king_wide"][0], EXTRA_PLANES["king_tight"][0]
# v1 の歩以外の打ち先（今の手番・過去の手番）と、それをまとめた v8 の 2枚
DROP_ROLES, PAST_DROP_ROLES = list(DROPPABLE_PLANES["drop_roles"]), list(DROPPABLE_PLANES["past_drop_roles"])
DROP_NOW = EXTRA_PLANES["drop_fouls"][0]
KING_TIGHT4 = EXTRA_PLANES["king_tight4"][0]
# v9: 新しい推論の版と、それが読まなくする元のプレーン
CHECKERS_V2, CHECKERS8 = DROPPABLE_PLANES["checkers_v2"][0], EXTRA_PLANES["checkers8"][0]
MEMO_V6, MEMO8 = DROPPABLE_PLANES["checker_memo_v6"][0], EXTRA_PLANES["checker_memo8"][0]
KING_TIGHT6 = EXTRA_PLANES["king_tight6"][0]
KING_TIGHT9 = EXTRA_PLANES["king_tight9"][0]


def as_before(x, old_planes, extras):
    """広げる前のネットに渡す入力: 先頭 `old_planes` 枚。`king_tight` を足したネットは元の相手玉の候補（89番）の代わりに
    締めた候補（124番）を読むので、比べる相手の 89番には 124番の値を入れる。`drop_fouls` を足したネットは歩以外の
    打ち先 6枚の列の平均を読むので、比べる相手の 6枚にはまとめたプレーンの値の 1/6 を入れる（列の和 × 1/6 = 平均）"""
    xb = x[:, :old_planes].clone()
    if "king_tight" in extras:
        xb[:, KING_WIDE] = x[:, KING_TIGHT]
    if "king_tight4" in extras:  # 89番の列は 152番へ移る（124番も一緒に読まなくなる）
        xb[:, KING_WIDE] = x[:, KING_TIGHT4]
    if "king_tight6" in extras:  # 89番の列は 173番へ移る（124番・152番も読まなくなる）
        xb[:, KING_WIDE] = x[:, KING_TIGHT6]
    if "king_tight9" in extras:  # 89番の列は 201番へ移る（124番・152番・173番も読まなくなる）
        xb[:, KING_WIDE] = x[:, KING_TIGHT9]
    if "checkers8" in extras:  # 88番の列は 171番へ移る
        xb[:, CHECKERS_V2] = x[:, CHECKERS8]
    if "checker_memo8" in extras and MEMO_V6 < old_planes:  # 131番の列は 172番へ移る
        xb[:, MEMO_V6] = x[:, MEMO8]
    if "drop_fouls" in extras:
        for k, roles in enumerate((DROP_ROLES, PAST_DROP_ROLES)):
            xb[:, roles] = x[:, DROP_NOW + k:DROP_NOW + k + 1] / len(roles)
    return xb


def step(learner, planes, seed=0):
    """適当な損失で1回更新する（optimizer の状態を作る）"""
    torch.manual_seed(seed)
    x = torch.rand(4, planes, 9, 9)
    logits, v = learner.net(x)
    learner.opt.zero_grad()
    (logits.square().mean() + v.square().mean()).backward()
    learner.opt.step()


def rnad_learner(planes=NUM_PLANES_DEDUCED, extras=()):
    torch.manual_seed(0)
    lr = RNaDLearner(PolicyValueNet(8, 1, planes, extras), CFG, DEV)
    step(lr, planes)
    return lr


def same(a, b, x_a, x_b, what):
    a, b = a.eval(), b.eval()
    with torch.no_grad():
        la, va = a(x_a)
        lb, vb = b(x_b)
    assert torch.allclose(la, lb, atol=1e-5) and torch.allclose(va, vb, atol=1e-6), what


def check_layout():
    spans = sorted(EXTRA_PLANES.values())
    assert spans[0][0] == NUM_PLANES_DEDUCED and sum(n for _, n in spans) == NUM_PLANES_V12 - NUM_PLANES_DEDUCED
    for (s, n), (t, _) in zip(spans, spans[1:]):
        assert s + n == t, "組は隙間なく並ぶ"
    assert planes_for([]) == NUM_PLANES_DEDUCED
    assert planes_for(["opp_hand"]) == planes_for(["opp_fouls", "opp_hand"]) == NUM_PLANES_V3
    assert planes_for(["king_fouls"]) == planes_for(["king_fouls", "opp_hand"]) == NUM_PLANES_V4
    for name in V5_GROUPS:
        assert planes_for([name]) == planes_for([name, "opp_hand"]) == NUM_PLANES_V5, name
    for name in V6_GROUPS:
        assert planes_for([name]) == planes_for([name, "pawn_files"]) == NUM_PLANES_V6, name
    for name in V7_GROUPS:
        assert planes_for([name]) == planes_for([name, "exposed"]) == NUM_PLANES_V7, name
    for name in V8_GROUPS:
        assert planes_for([name]) == planes_for([name, "ray_hits"]) == NUM_PLANES_V8, name
    for name in V9_GROUPS:
        assert planes_for([name]) == planes_for([name, "opp_board"]) == NUM_PLANES_V9, name
    for name in V10_GROUPS:
        assert planes_for([name]) == planes_for([name, "hand_total"]) == NUM_PLANES_V10, name
    for name in V11_GROUPS:
        assert planes_for([name]) == planes_for([name, "king_tight9"]) == NUM_PLANES_V11, name
    for name in V12_GROUPS:
        assert planes_for([name]) == planes_for([name, "move_fouls"]) == NUM_PLANES_V12, name
    assert sorted(V5_GROUPS + V6_GROUPS + V7_GROUPS + V8_GROUPS + V9_GROUPS + V10_GROUPS + V11_GROUPS + V12_GROUPS
                  + ["opp_hand", "opp_fouls", "king_fouls"]) \
        == sorted(EXTRA_PLANES)
    # 置き換える組の名前とプレーンの対応: i 番目の名前は組の i 番目のプレーンが代わりに読む
    for name, drops in REPLACES.items():
        assert all(d in DROPPABLE_PLANES and 0 <= k < EXTRA_PLANES[name][1] for d, k in drops), name
    # フラグは組の全部を1つずつ指し、フラグから組の名前が取れる
    assert sorted(EXTRA_FLAGS.values()) == sorted(EXTRA_PLANES)
    ap = argparse.ArgumentParser()
    add_extra_flags(ap)
    assert extras_from_args(ap.parse_args([])) == []
    for flag, name in EXTRA_FLAGS.items():
        assert extras_from_args(ap.parse_args(["--" + flag.replace("_", "-")])) == [name], flag
    try:
        import tsuitate_rl
    except ImportError:
        print("tsuitate_rl が無いので Rust 側との照合は飛ばす")
        return
    assert tsuitate_rl.NUM_PLANES_V3 == NUM_PLANES_V3 and tsuitate_rl.NUM_PLANES_V4 == NUM_PLANES_V4
    assert tsuitate_rl.NUM_PLANES_V5 == NUM_PLANES_V5 and tsuitate_rl.NUM_PLANES_V6 == NUM_PLANES_V6
    assert tsuitate_rl.NUM_PLANES_V7 == NUM_PLANES_V7 and tsuitate_rl.NUM_PLANES_V8 == NUM_PLANES_V8
    assert tsuitate_rl.NUM_PLANES_V9 == NUM_PLANES_V9 and tsuitate_rl.NUM_PLANES_V10 == NUM_PLANES_V10
    assert tsuitate_rl.NUM_PLANES_V11 == NUM_PLANES_V11 and tsuitate_rl.NUM_PLANES_V12 == NUM_PLANES_V12
    assert [list(g) for g in tsuitate_rl.DROP_ROLE_PLANES] == [DROP_ROLES, PAST_DROP_ROLES], tsuitate_rl.DROP_ROLE_PLANES
    assert dict(tsuitate_rl.EXTRA_PLANE_GROUPS) == {k: tuple(v) for k, v in EXTRA_PLANES.items()}, \
        (tsuitate_rl.EXTRA_PLANE_GROUPS, EXTRA_PLANES)


def check_mask():
    for planes, extras in CHOICES:
        what = f"{planes}枚 {extras}"
        lr = rnad_learner(planes, extras)
        off = unused_planes(planes, extras)
        net = lr.net
        assert net.config["extras"] == sorted(extras)
        assert (net.stem.weight[:, off] == 0).all(), what
        torch.manual_seed(3)
        x = torch.rand(8, planes, 9, 9)
        y = x.clone()
        y[:, off] = torch.rand(8, len(off), 9, 9) * 3
        same(net, net, x, y, f"{what}: 使わない組の値で出力が変わった")
        # 勾配も来ない（何回更新しても 0 のまま）
        net.train()
        logits, v = net(y)
        lr.opt.zero_grad()
        (logits.square().mean() + v.square().mean()).backward()
        g = net.stem.weight.grad
        assert (g[:, off] == 0).all() and (g.abs().sum() > 0), what
        lr.opt.step()
        assert (net.stem.weight[:, off] == 0).all(), what
        for name in extras:
            if set(span(name)) <= set(off):  # 別の組に置き換えられて読まない組（king_tight4 と一緒の king_tight）
                continue
            assert g[:, span(name)].abs().sum() > 0, f"{what}: 使う組 {name} に勾配が来ない"
    # v1・v2 は組を持てない・後の版の組は前の版のネットに入らない・知らない組は止める
    for bad in ((NUM_PLANES_DEDUCED, ["opp_hand"]), (NUM_PLANES_V3, ["king_fouls"]), (NUM_PLANES_V3, ["nope"]),
                (NUM_PLANES_V4, ["pawn_files"]), (NUM_PLANES_V3, ["lost_fresh"])):
        try:
            PolicyValueNet(8, 1, *bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} を受け付けた")


def check_widen_rnad():
    base = rnad_learner()
    ck = base.state_dict()
    for planes, extras in CHOICES:
        wide = widen_checkpoint(ck, planes, extras)
        assert wide["config"]["planes"] == planes and wide["config"]["extras"] == sorted(extras)
        assert ck["config"]["planes"] == NUM_PLANES_DEDUCED and "extras" not in ck["config"], "元を書き換えた"
        other = RNaDLearner(PolicyValueNet.from_config(wide["config"]), CFG, DEV)
        other.load_state_dict(wide)
        torch.manual_seed(1)
        x = torch.rand(16, planes, 9, 9) * 2
        for name in ("net", "target", "prev", "prev_"):
            same(getattr(base, name), getattr(other, name), as_before(x, NUM_PLANES_DEDUCED, extras), x,
                 f"{planes} {extras} {name}")
        st = other.opt.state_dict()["state"][0]
        assert st["exp_avg_sq"].shape[1] == planes
        assert (st["exp_avg_sq"][:, NUM_PLANES_DEDUCED:] > 0).all()
        # 足した列の 1次モーメントは 0 から。締めた相手玉の候補・まとめた打ちの反則だけは元の列から移したもの
        moved = (([KING_TIGHT] if "king_tight" in extras else []) + ([DROP_NOW, DROP_NOW + 1] if "drop_fouls" in extras else [])
                 + ([KING_TIGHT4] if "king_tight4" in extras else []) + ([KING_TIGHT6] if "king_tight6" in extras else [])
                 + ([KING_TIGHT9] if "king_tight9" in extras else []) + ([CHECKERS8] if "checkers8" in extras else []))
        zero = [i for i in range(NUM_PLANES_DEDUCED, planes) if i not in moved]
        assert (st["exp_avg"][:, zero] == 0).all()
        step(other, planes, seed=2)


def check_widen_mmd():
    torch.manual_seed(0)
    base = MMDLearner(PolicyValueNet(8, 1, NUM_PLANES_DEDUCED), make_config(), DEV)
    step(base, NUM_PLANES_DEDUCED)
    ck = base.state_dict()
    for planes, extras in [c for c in CHOICES if c[1]]:
        wide = widen_checkpoint(ck, planes, extras)
        other = MMDLearner(PolicyValueNet.from_config(wide["config"]), make_config(), DEV)
        other.load_state_dict(wide)
        torch.manual_seed(1)
        x = torch.rand(16, planes, 9, 9) * 2
        for name in ("net", "target", "magnet_net"):
            same(getattr(base, name), getattr(other, name), as_before(x, NUM_PLANES_DEDUCED, extras), x,
                 f"MMD {extras} {name}")
        assert (other.opt.state_dict()["state"][0]["exp_avg_sq"][:, NUM_PLANES_DEDUCED:] > 0).all()
        step(other, planes, seed=2)
    # --init から始めたばかり（Adam の状態が空）の checkpoint も広げられる
    empty = MMDLearner(PolicyValueNet(8, 1, NUM_PLANES_DEDUCED), make_config(), DEV).state_dict()
    assert widen_checkpoint(empty, NUM_PLANES_V4, ["king_fouls"])["config"]["extras"] == ["king_fouls"]
    assert widen_checkpoint(empty, NUM_PLANES_V5, ["pawn_files"])["config"]["extras"] == ["pawn_files"]


def check_add_later():
    """v3 で opp_hand だけ使って学習した後に、opp_fouls を足す（101枚のまま）・king_fouls を足す（102枚へ広げる）・
    v5 の組を足す（124枚へ広げる）"""
    lr = rnad_learner(NUM_PLANES_V3, ["opp_hand"])
    for s in range(3):
        step(lr, NUM_PLANES_V3, seed=10 + s)
    ck = lr.state_dict()
    fouls = span("opp_fouls")
    before = ck["opt"]["state"][0]["exp_avg_sq"][:, fouls]
    torch.manual_seed(4)
    x = torch.rand(16, NUM_PLANES_V5, 9, 9) * 2
    for planes, extras, added in ((NUM_PLANES_V3, ["opp_hand", "opp_fouls"], fouls),
                                  (NUM_PLANES_V4, ["opp_hand", "king_fouls"], span("king_fouls")),
                                  (NUM_PLANES_V5, ["opp_hand", "lost_roles", "pawn_files"],
                                   span("lost_roles") + span("pawn_files")),
                                  (NUM_PLANES_V5, ["opp_hand", *V5_GROUPS], [i for n in V5_GROUPS for i in span(n)])):
        wide = widen_checkpoint(ck, planes, extras)
        assert wide["config"]["planes"] == planes and wide["config"]["extras"] == sorted(extras)
        other = RNaDLearner(PolicyValueNet.from_config(wide["config"]), CFG, DEV)
        other.load_state_dict(wide)
        xa = x[:, :planes].clone()
        xa[:, added] = 0
        same(lr.net, other.net, x[:, :NUM_PLANES_V3], x[:, :planes], f"{extras}: 足した直後は元と同じ関数")
        same(lr.net, other.net, xa[:, :NUM_PLANES_V3], x[:, :planes], f"{extras}: 足した組の列は 0 から始まる")
        after = other.opt.state_dict()["state"][0]["exp_avg_sq"][:, added]
        assert (after > 0).all(), f"{extras}: 足した組の 2次モーメントが 0"
        step(other, planes, seed=20)
    after = widen_checkpoint(ck, NUM_PLANES_V3, ["opp_hand", "opp_fouls"])["opt"]["state"][0]["exp_avg_sq"][:, fouls]
    assert not torch.equal(before, after), "使っていなかった組の 2次モーメントを入れ直していない"
    for planes, bad in ((NUM_PLANES_V3, ["opp_fouls"]), (NUM_PLANES_V3, ["opp_hand"]),
                        (NUM_PLANES_V3, ["opp_hand", "king_fouls"]), (NUM_PLANES_V4, ["opp_hand", "cap_roles"]),
                        (NUM_PLANES_V5, ["cap_roles"])):
        try:
            widen_checkpoint(ck, planes, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{planes} {bad}: 組を外す・何も変えない・入らない指定を受け付けた")


def check_export():
    for planes, extras in CHOICES:
        torch.manual_seed(5)
        net = PolicyValueNet(8, 1, planes, extras).eval()
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "w.bin"
            write_weights(net, path)
            back = read_weights(path).eval()
        assert back.config == net.config, (back.config, net.config)
        off = unused_planes(planes, extras)
        assert (back.stem.weight[:, off] == 0).all()
        torch.manual_seed(6)
        x = torch.rand(8, planes, 9, 9)
        same(net, back, x, x, f"書き出し {planes} {extras}")
        # 読み戻したネットを、入力を消さないネット（Rust 側と同じ = 観測を全部読む）に移しても同じ
        every = [n for n, (s, k) in EXTRA_PLANES.items() if s + k <= planes]
        raw = PolicyValueNet(8, 1, planes, every, drop=())
        raw.load_state_dict(back.state_dict())
        same(back, raw, x, x, f"使わない組の列が 0 でない {planes} {extras}")


def check_replace():
    """締めた相手玉の候補（king_tight）は、元の候補（確定事実の 89番）の代わりに読む:
    - 組を選んで作ったネットは 89番を読まない（config の drop。入力を変えても出力が同じ・列は 0・勾配が来ない）
    - 組を選ばないネット・drop を空にしたネット（全部読む = pad_planes と Rust 側）は 89番を読む
    - 既存の checkpoint に足すと、89番の列の重みと Adam の状態を 124番へ移す。広げた直後は「89番の代わりに 124番を
      読む」ネットで、89番の値にはよらない。もう一度別の組を足しても移し直さない
    - 書き出した重みは 89番の列が 0 で、ヘッダに drop が残る"""
    from rnad import pad_planes
    torch.manual_seed(7)
    x = torch.rand(8, NUM_PLANES_V6, 9, 9)
    y = x.clone()
    y[:, KING_WIDE] = torch.rand(8, 9, 9) * 3
    tight = rnad_learner(NUM_PLANES_V6, ["king_tight"]).net
    assert tight.config["drop"] == ["king_wide"] and KING_WIDE in unused_planes(NUM_PLANES_V6, ["king_tight"])
    assert (tight.stem.weight[:, KING_WIDE] == 0).all()
    same(tight, tight, x, y, "king_tight のネットが 89番を読んだ")
    plain = rnad_learner(NUM_PLANES_V6, ["check_clock"]).net
    assert "drop" not in plain.config and KING_WIDE not in unused_planes(NUM_PLANES_V6, ["check_clock"])
    assert (plain.stem.weight[:, KING_WIDE] != 0).any()
    every = PolicyValueNet(8, 1, NUM_PLANES_V12, sorted(EXTRA_PLANES), drop=())
    assert "drop" not in every.config and every.in_off is None
    # 89番を読む v5 のネットを 136枚へ積み直しても（相手のネットをまとめて推論するとき）、89番を読んだまま
    old = rnad_learner(NUM_PLANES_V5, ["opp_hand", "pawn_files"])
    for s_ in range(3):
        step(old, NUM_PLANES_V5, seed=30 + s_)
    padded = pad_planes(old.net, NUM_PLANES_V6)
    same(old.net, padded, y[:, :NUM_PLANES_V5], y, "積み直したネットが 89番を読まなくなった")
    with torch.no_grad():
        a, b = old.net.eval()(x[:, :NUM_PLANES_V5])[0], old.net(y[:, :NUM_PLANES_V5])[0]
    assert not torch.allclose(a, b), "検査の入力で 89番が効いていない"
    # 既存の checkpoint に足す
    ck = old.state_dict()
    wide = widen_checkpoint(ck, NUM_PLANES_V6, ["opp_hand", "pawn_files", "king_tight"])
    assert wide["config"]["drop"] == ["king_wide"] and "drop" not in ck["config"]
    other = RNaDLearner(PolicyValueNet.from_config(wide["config"]), CFG, DEV)
    other.load_state_dict(wide)
    for name in ("net", "target", "prev", "prev_"):
        a, b = getattr(old, name), getattr(other, name)
        same(a, b, as_before(x, NUM_PLANES_V5, ["king_tight"]), x, f"移し替え {name}")
        same(b, b, x, y, f"移し替えた後も 89番を読んでいる {name}")
        assert torch.equal(wide[name]["stem.weight"][:, KING_TIGHT], ck[name]["stem.weight"][:, KING_WIDE])
        assert (wide[name]["stem.weight"][:, KING_WIDE] == 0).all()
    st0, st1 = ck["opt"]["state"][0], wide["opt"]["state"][0]
    assert torch.equal(st1["exp_avg"][:, KING_TIGHT], st0["exp_avg"][:, KING_WIDE])
    assert torch.equal(st1["exp_avg_sq"][:, KING_TIGHT], st0["exp_avg_sq"][:, KING_WIDE])
    assert (st1["exp_avg"][:, KING_WIDE] == 0).all()
    step(other, NUM_PLANES_V6, seed=40)
    assert (other.net.stem.weight[:, KING_WIDE] == 0).all(), "読まない列が動いた"
    # もう一度別の組を足しても、移し直さない（124番は学習した重みのまま、drop も残る）
    again = widen_checkpoint(other.state_dict(), NUM_PLANES_V6, ["opp_hand", "pawn_files", "king_tight", "king_lines"])
    assert again["config"]["drop"] == ["king_wide"]
    assert torch.equal(again["net"]["stem.weight"][:, KING_TIGHT], other.net.stem.weight[:, KING_TIGHT])
    # v1・v2 の版が違うだけの checkpoint（89番を読んでいる 91枚）からも移す
    v2 = rnad_learner()
    w2 = widen_checkpoint(v2.state_dict(), NUM_PLANES_V6, ["king_tight"])
    assert torch.equal(w2["net"]["stem.weight"][:, KING_TIGHT], v2.net.stem.weight[:, KING_WIDE])
    # 書き出し
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "w.bin"
        write_weights(other.net.eval(), path)
        back = read_weights(path).eval()
    assert back.config["drop"] == ["king_wide"] and (back.stem.weight[:, KING_WIDE] == 0).all()
    same(other.net, back, y, y, "書き出し（king_tight）")


def check_replace_drop_fouls():
    """歩以外の打ちの反則をまとめた組（drop_fouls、v8）は、v1 の歩以外の打ち先 12枚の代わりに読む:
    - 組を選んで作ったネットは 12枚を読まない（歩の打ち先 43番・53番は読む）。選ばないネット・drop を空にしたネットは読む
    - 既存の checkpoint に足すと、今の手番・過去の手番それぞれ 6列の平均を 150番・151番へ移す（Adam の状態も）
    - 書き出した重みは 12枚の列が 0 で、ヘッダに drop が残る"""
    pawn = [DROP_ROLES[0] - 1, PAST_DROP_ROLES[0] - 1]
    torch.manual_seed(8)
    x = torch.rand(8, NUM_PLANES_V8, 9, 9)
    y = x.clone()
    y[:, DROP_ROLES + PAST_DROP_ROLES] = torch.rand(8, 12, 9, 9) * 3
    z = x.clone()
    z[:, pawn] = torch.rand(8, 2, 9, 9) * 3
    merged = rnad_learner(NUM_PLANES_V8, ["drop_fouls"]).net
    assert merged.config["drop"] == ["drop_roles", "past_drop_roles"]
    off = unused_planes(NUM_PLANES_V8, ["drop_fouls"])
    assert set(DROP_ROLES + PAST_DROP_ROLES) <= set(off) and not set(pawn) & set(off)
    assert (merged.stem.weight[:, DROP_ROLES + PAST_DROP_ROLES] == 0).all()
    same(merged, merged, x, y, "drop_fouls のネットが歩以外の打ち先を読んだ")
    with torch.no_grad():
        assert not torch.allclose(merged.eval()(x)[0], merged(z)[0]), "歩の打ち先を読んでいない"
    # king_tight と一緒に選ぶと両方読まない
    both = PolicyValueNet(8, 1, NUM_PLANES_V8, ["drop_fouls", "king_tight"])
    assert both.config["drop"] == ["drop_roles", "king_wide", "past_drop_roles"]
    four = PolicyValueNet(8, 1, NUM_PLANES_V8, ["king_tight4"])
    assert four.config["drop"] == ["king_tight_v6", "king_wide"]
    assert {KING_WIDE, KING_TIGHT} <= set(unused_planes(NUM_PLANES_V8, ["king_tight4"]))
    # king_tight を読んでいた v7 のネットに king_tight4 を足すと、124番の列が 152番へ移る
    k7 = rnad_learner(NUM_PLANES_V7, ["king_tight"])
    k8 = widen_checkpoint(k7.state_dict(), NUM_PLANES_V8, ["king_tight", "king_tight4"])
    assert k8["config"]["drop"] == ["king_tight_v6", "king_wide"]
    assert torch.equal(k8["net"]["stem.weight"][:, KING_TIGHT4], k7.net.stem.weight[:, KING_TIGHT])
    assert (k8["net"]["stem.weight"][:, [KING_WIDE, KING_TIGHT]] == 0).all()
    k8n = RNaDLearner(PolicyValueNet.from_config(k8["config"]), CFG, DEV)
    k8n.load_state_dict(k8)
    xk = x[:, :NUM_PLANES_V7].clone()
    xk[:, KING_TIGHT] = x[:, KING_TIGHT4]
    same(k7.net, k8n.net, xk, x, "king_tight → king_tight4 の移し替え")
    # king_tight を読んでいない v2 のネットに king_tight と king_tight4 を一度に足す: 89番の列は 152番へ移り、124番は
    # king_tight4 が読まなくするので 0 のまま（89番の写しを残さない）。残ると、マスクを外して重みを写す pad_planes
    # （相手のネットをまとめて推論するとき）だけが 124番を読む別の関数になる
    from rnad import pad_planes
    v2 = rnad_learner()
    for s_ in range(3):
        step(v2, NUM_PLANES_DEDUCED, seed=70 + s_)
    ck2 = v2.state_dict()
    b8 = widen_checkpoint(ck2, NUM_PLANES_V8, ["king_tight", "king_tight4"])
    assert b8["config"]["drop"] == ["king_tight_v6", "king_wide"]
    off8 = unused_planes(NUM_PLANES_V8, ["king_tight", "king_tight4"])
    assert {KING_WIDE, KING_TIGHT} <= set(off8)
    b8n = RNaDLearner(PolicyValueNet.from_config(b8["config"]), CFG, DEV)
    b8n.load_state_dict(b8)
    for name in ("net", "target", "prev", "prev_"):
        assert torch.equal(b8[name]["stem.weight"][:, KING_TIGHT4], ck2[name]["stem.weight"][:, KING_WIDE])
        assert (b8[name]["stem.weight"][:, off8] == 0).all(), f"読まない列に重みが残った {name}"
        same(getattr(v2, name), getattr(b8n, name), as_before(x, NUM_PLANES_DEDUCED, ["king_tight4"]), x,
             f"一度に足した移し替え {name}")
    assert (b8["opt"]["state"][0]["exp_avg"][:, off8] == 0).all()
    same(b8n.net, pad_planes(b8n.net, NUM_PLANES_V8), x, x, "一度に足したネットを積み直すと別の関数になった")
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "w.bin"
        write_weights(b8n.net.eval(), path)
        same(b8n.net, read_weights(path).eval(), x, x, "書き出し（king_tight と king_tight4 を一度に足した）")
    # 読まない列に重みが残った checkpoint（直す前の widen_planes が作ったもの）を積み直しても、その列は読まない
    with torch.no_grad():
        b8n.net.stem.weight[:, KING_TIGHT] = 1.0
    same(b8n.net, pad_planes(b8n.net, NUM_PLANES_V8), x, x, "積み直しが読まない列の重みを写した")
    plain = rnad_learner(NUM_PLANES_V8, ["ray_hits"]).net
    assert "drop" not in plain.config and (plain.stem.weight[:, DROP_ROLES] != 0).any()
    # v7 の checkpoint（12枚を読む）に足す
    old = rnad_learner(NUM_PLANES_V7, ["king_tight", "ray_hits"])
    for s_ in range(3):
        step(old, NUM_PLANES_V7, seed=50 + s_)
    ck = old.state_dict()
    wide = widen_checkpoint(ck, NUM_PLANES_V8, ["drop_fouls", "king_tight", "ray_hits"])
    assert wide["config"]["drop"] == ["drop_roles", "king_wide", "past_drop_roles"]
    other = RNaDLearner(PolicyValueNet.from_config(wide["config"]), CFG, DEV)
    other.load_state_dict(wide)
    for name in ("net", "target", "prev", "prev_"):
        a, b = getattr(old, name), getattr(other, name)
        same(a, b, as_before(x, NUM_PLANES_V7, ["drop_fouls"]), x, f"移し替え {name}")
        same(b, b, x, y, f"移し替えた後も歩以外の打ち先を読んでいる {name}")
        w0, w1 = ck[name]["stem.weight"], wide[name]["stem.weight"]
        for k, roles in enumerate((DROP_ROLES, PAST_DROP_ROLES)):
            assert torch.allclose(w1[:, DROP_NOW + k], w0[:, roles].mean(dim=1))
            assert (w1[:, roles] == 0).all()
        assert torch.equal(w1[:, pawn], w0[:, pawn]), "歩の打ち先の列が変わった"
    st0, st1 = ck["opt"]["state"][0], wide["opt"]["state"][0]
    for k, roles in enumerate((DROP_ROLES, PAST_DROP_ROLES)):
        assert torch.allclose(st1["exp_avg_sq"][:, DROP_NOW + k], st0["exp_avg_sq"][:, roles].mean(dim=1))
        assert (st1["exp_avg"][:, roles] == 0).all()
    step(other, NUM_PLANES_V8, seed=60)
    assert (other.net.stem.weight[:, DROP_ROLES + PAST_DROP_ROLES] == 0).all(), "読まない列が動いた"
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "w.bin"
        write_weights(other.net.eval(), path)
        back = read_weights(path).eval()
    assert back.config["drop"] == ["drop_roles", "king_wide", "past_drop_roles"]
    assert (back.stem.weight[:, DROP_ROLES + PAST_DROP_ROLES] == 0).all()
    same(other.net, back, y, y, "書き出し（drop_fouls）")


def check_replace_v9():
    """v9 の新しい推論の版（checkers8 / checker_memo8 / king_tight6）は、元のプレーンの代わりに読む:
    - 組を選んで作ったネットは元のプレーンを読まない（king_tight6 は 89番・124番・152番のどれも読まない）
    - 元のプレーンを読んでいた v8 の checkpoint に足すと、その列の重みを新しい列へ移し、広げた直後は同じ関数
    - hand_total は何も置き換えない"""
    torch.manual_seed(9)
    x = torch.rand(8, NUM_PLANES_V9, 9, 9)
    six = PolicyValueNet(8, 1, NUM_PLANES_V9, ["king_tight6"])
    assert six.config["drop"] == ["king_tight4_v8", "king_tight_v6", "king_wide"]
    assert {KING_WIDE, KING_TIGHT, KING_TIGHT4} <= set(unused_planes(NUM_PLANES_V9, ["king_tight6"]))
    chk = PolicyValueNet(8, 1, NUM_PLANES_V9, ["checkers8", "checker_memo", "checker_memo8"])
    assert chk.config["drop"] == ["checker_memo_v6", "checkers_v2"]
    assert {CHECKERS_V2, MEMO_V6} <= set(unused_planes(NUM_PLANES_V9, ["checkers8", "checker_memo", "checker_memo8"]))
    y = x.clone()
    y[:, [CHECKERS_V2, MEMO_V6, KING_WIDE, KING_TIGHT, KING_TIGHT4]] = torch.rand(8, 5, 9, 9) * 3
    both = rnad_learner(NUM_PLANES_V9, ["checker_memo", "checker_memo8", "checkers8", "king_tight6"]).net
    same(both, both, x, y, "v9 の組のネットが元のプレーンを読んだ")
    assert "drop" not in PolicyValueNet(8, 1, NUM_PLANES_V9, ["hand_total"]).config
    # 152番・88番・131番を読む v8 のネットに足す
    v8 = rnad_learner(NUM_PLANES_V8, ["checker_memo", "king_tight4", "opp_board"])
    for s_ in range(3):
        step(v8, NUM_PLANES_V8, seed=80 + s_)
    ck = v8.state_dict()
    extras = ["checker_memo", "checker_memo8", "checkers8", "hand_total", "king_tight4", "king_tight6", "opp_board"]
    wide = widen_checkpoint(ck, NUM_PLANES_V9, extras)
    assert wide["config"]["drop"] == ["checker_memo_v6", "checkers_v2", "king_tight4_v8", "king_tight_v6", "king_wide"]
    other = RNaDLearner(PolicyValueNet.from_config(wide["config"]), CFG, DEV)
    other.load_state_dict(wide)
    for name in ("net", "target", "prev", "prev_"):
        w0, w1 = ck[name]["stem.weight"], wide[name]["stem.weight"]
        assert torch.equal(w1[:, KING_TIGHT6], w0[:, KING_TIGHT4])
        assert torch.equal(w1[:, CHECKERS8], w0[:, CHECKERS_V2])
        assert torch.equal(w1[:, MEMO8], w0[:, MEMO_V6])
        assert (w1[:, [KING_TIGHT4, CHECKERS_V2, MEMO_V6]] == 0).all()
        xb = x[:, :NUM_PLANES_V8].clone()
        xb[:, KING_TIGHT4] = x[:, KING_TIGHT6]
        xb[:, CHECKERS_V2] = x[:, CHECKERS8]
        xb[:, MEMO_V6] = x[:, MEMO8]
        same(getattr(v8, name), getattr(other, name), xb, x, f"v8 → v9 の移し替え {name}")
    step(other, NUM_PLANES_V9, seed=90)
    assert (other.net.stem.weight[:, [KING_TIGHT4, CHECKERS_V2, MEMO_V6]] == 0).all(), "読まない列が動いた"


def check_replace_v10():
    """v10 の規則 1〜9 の玉の候補（king_tight9）は、規則 1〜6 の版（173番）と元の候補の代わりに読む:
    - 組を選んで作ったネットは 89番・124番・152番・173番を読まない
    - 173番を読んでいた v9 の checkpoint に足すと、その列の重みを 201番へ移し、広げた直後は同じ関数"""
    torch.manual_seed(10)
    x = torch.rand(8, NUM_PLANES_V10, 9, 9)
    nine = PolicyValueNet(8, 1, NUM_PLANES_V10, ["king_tight9"])
    assert nine.config["drop"] == ["king_tight4_v8", "king_tight6_v9", "king_tight_v6", "king_wide"]
    assert {KING_WIDE, KING_TIGHT, KING_TIGHT4, KING_TIGHT6} <= set(unused_planes(NUM_PLANES_V10, ["king_tight9"]))
    y = x.clone()
    y[:, [KING_WIDE, KING_TIGHT, KING_TIGHT4, KING_TIGHT6]] = torch.rand(8, 4, 9, 9) * 3
    net = rnad_learner(NUM_PLANES_V10, ["king_tight6", "king_tight9"]).net
    same(net, net, x, y, "king_tight9 のネットが元の玉の候補を読んだ")
    # 173番を読む v9 のネットに足す
    v9 = rnad_learner(NUM_PLANES_V9, ["hand_total", "king_tight6"])
    for s_ in range(3):
        step(v9, NUM_PLANES_V9, seed=100 + s_)
    ck = v9.state_dict()
    wide = widen_checkpoint(ck, NUM_PLANES_V10, ["hand_total", "king_tight6", "king_tight9"])
    assert wide["config"]["drop"] == ["king_tight4_v8", "king_tight6_v9", "king_tight_v6", "king_wide"]
    other = RNaDLearner(PolicyValueNet.from_config(wide["config"]), CFG, DEV)
    other.load_state_dict(wide)
    for name in ("net", "target", "prev", "prev_"):
        w0, w1 = ck[name]["stem.weight"], wide[name]["stem.weight"]
        assert torch.equal(w1[:, KING_TIGHT9], w0[:, KING_TIGHT6])
        assert (w1[:, [KING_TIGHT6]] == 0).all()
        xb = x[:, :NUM_PLANES_V9].clone()
        xb[:, KING_TIGHT6] = x[:, KING_TIGHT9]
        same(getattr(v9, name), getattr(other, name), xb, x, f"v9 → v10 の移し替え {name}")
    step(other, NUM_PLANES_V10, seed=110)
    assert (other.net.stem.weight[:, [KING_TIGHT6]] == 0).all(), "読まない列が動いた"


def check_with_extras():
    try:
        import train_rnad
    except ImportError as e:
        print(f"train_rnad を読めない（{e}）ので with_extras は飛ばす")
        return
    ck = rnad_learner().state_dict()
    assert train_rnad.with_extras(ck, [], "v2") is ck
    wide = train_rnad.with_extras(ck, ["opp_fouls"], "v2")
    assert wide["config"]["planes"] == NUM_PLANES_V3 and wide["config"]["extras"] == ["opp_fouls"]
    assert train_rnad.with_extras(wide, ["opp_fouls"], "v3") is wide
    v3 = train_rnad.with_extras(wide, ["opp_fouls", "opp_hand"], "v3")
    assert v3["config"]["planes"] == NUM_PLANES_V3 and v3["config"]["extras"] == ["opp_fouls", "opp_hand"]
    v4 = train_rnad.with_extras(wide, ["opp_fouls", "king_fouls"], "v3")
    assert v4["config"]["planes"] == NUM_PLANES_V4 and v4["config"]["extras"] == ["king_fouls", "opp_fouls"]
    only_king = train_rnad.with_extras(ck, ["king_fouls"], "v2")
    assert only_king["config"]["planes"] == NUM_PLANES_V4 and only_king["config"]["extras"] == ["king_fouls"]
    # v4 の checkpoint に v5 の組を足す（124枚へ広がる）・v2 から v5 の組だけ
    v5 = train_rnad.with_extras(v4, ["opp_fouls", "king_fouls", "pawn_files", "lost_fresh"], "v4")
    assert v5["config"]["planes"] == NUM_PLANES_V5
    assert v5["config"]["extras"] == ["king_fouls", "lost_fresh", "opp_fouls", "pawn_files"]
    assert train_rnad.with_extras(v5, ["opp_fouls", "king_fouls", "pawn_files", "lost_fresh"], "v5") is v5
    only_cap = train_rnad.with_extras(ck, ["cap_roles"], "v2")
    assert only_cap["config"]["planes"] == NUM_PLANES_V5 and only_cap["config"]["extras"] == ["cap_roles"]
    v1 = RNaDLearner(PolicyValueNet(8, 1, NUM_PLANES), CFG, DEV).state_dict()
    for c, want in ((wide, []), (wide, ["opp_hand"]), (v4, ["opp_fouls"]), (v1, ["opp_hand"]),
                    (v5, ["opp_fouls", "king_fouls", "pawn_files"]), (v1, ["lost_roles"])):
        try:
            train_rnad.with_extras(c, want, "x")
        except SystemExit:
            pass
        else:
            raise AssertionError(f"{c['config']} → {want} を受け付けた")
    for extras, planes in ((["opp_hand"], NUM_PLANES_V3), (["king_fouls"], NUM_PLANES_V4),
                           (["lost_fresh"], NUM_PLANES_V5), (["king_tight"], NUM_PLANES_V6),
                           (["ray_hits"], NUM_PLANES_V7), (["drop_fouls"], NUM_PLANES_V8), (["king_tight4"], NUM_PLANES_V8),
                           (["home_knights"], NUM_PLANES_V8), (["opp_board"], NUM_PLANES_V8),
                           (["checkers8"], NUM_PLANES_V9), (["hand_total"], NUM_PLANES_V9),
                           (["king_free"], NUM_PLANES_V10), (["opp_seq"], NUM_PLANES_V10), (["king_tight9"], NUM_PLANES_V10),
                           (["move_fouls"], NUM_PLANES_V11), (["carried_block"], NUM_PLANES_V11),
                           (["empty_fresh"], NUM_PLANES_V12), (["check_resolve"], NUM_PLANES_V12),
                           (sorted(EXTRA_PLANES), NUM_PLANES_V12)):
        net = train_rnad.load_net("none", 8, 1, extras=extras)
        assert net.config["planes"] == planes and net.config["extras"] == extras


def main():
    check_layout()
    check_mask()
    check_replace()
    check_replace_drop_fouls()
    check_replace_v9()
    check_replace_v10()
    check_widen_rnad()
    check_widen_mmd()
    check_add_later()
    check_export()
    check_with_extras()
    print("ok")


if __name__ == "__main__":
    main()
