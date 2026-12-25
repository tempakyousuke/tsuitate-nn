"""checkpoint の入力プレーンを広げる・足す（tsuitate-bot の `rl::encode`）。

    .venv/bin/python rnad/widen_planes.py <元の checkpoint.pt> <出力の checkpoint.pt> [--planes 91]
    .venv/bin/python rnad/widen_planes.py <元> <出力> [--opp-hand-planes] [--opp-foul-planes] [--king-foul-planes]
        [--lost-fresh-planes] [--lost-role-planes] [--cap-role-planes] [--pawn-file-planes]

- **v1 → v2**（`--planes 91`、既定）: v1 の 86枚の後ろに確定事実のプレーン 5枚
- **v2 → v3**（`--planes 101`）: v2 の後ろに相手の持ち駒の上界（7枚）と相手の反則の時系列（3枚）
- **→ v4**（`--planes 102`）: v3 の後ろに玉の移動で反則したマス（1枚）
- **→ v5**（`--planes 124`）: v4 の後ろに取った駒・取られた駒の一覧（取られた駒種の鮮度 7枚・取られた駒種ごとのマス 7枚・
  取った駒種ごとのマス 7枚・相手の歩を取った筋 1枚）
- 組のフラグを付けると、プレーン数の既定はその組が入る最小の版。どの組を**使う**かはフラグで選ぶ
  （`--opp-hand-planes` = 案3、`--opp-foul-planes` = 案4、`--king-foul-planes` = 玉の反則マス、
  `--lost-fresh-planes` / `--lost-role-planes` / `--cap-role-planes` / `--pawn-file-planes` = v5 の4組）。
  選ばなかった組はネットが入力を 0 にして読まない（`model.PolicyValueNet`）。v3 以降の checkpoint に組を後から足すときも
  同じフラグで足せる（組を外すことはできない）。学習の `train_rnad.py` の同名のフラグはこれを読み込み時に行う

足した列（と新しく使い始める組の列）は stem の重みを **0** にするので、元と同じ関数から学習を続けられる。
R-NaD（net / target / prev / prev_）・MMD（net / target / magnet_net）・模倣学習（state_dict）の checkpoint を読める。

optimizer（Adam）の状態も stem の分を広げる:
- exp_avg は 0
- exp_avg_sq は**同じ出力チャネル・同じカーネル位置の、今使っている列の平均**（0 なら全体の平均）。0 にすると bias 補正後の
  2次モーメントが勾配の 2乗の 0.1% から始まり、足した列だけ最初の数百更新で約30倍の歩幅で動く。v3 で使っていなかった組の
  列は勾配が来ないあいだに 2次モーメントが減衰しているので、組を後から足すときも同じように入れ直す
ネットの形（`config["planes"]` と v3 以降の `config["extras"]`）以外の設定・step・乱数・補助ヘッドは元のまま。
"""

import argparse
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model import (DROPPABLE_PLANES, EXTENDED_PLANES, EXTRA_PLANES, NUM_PLANES_DEDUCED, REPLACES,  # noqa: E402
                   default_drop, normalize_extras, planes_for, unused_planes)

STEM = "stem.weight"
NETS = ("net", "target", "prev", "prev_", "magnet_net", "state_dict")
# 学習のフラグ名 → 組の名前（train_rnad.py と共有）
EXTRA_FLAGS = {"opp_hand_planes": "opp_hand", "opp_foul_planes": "opp_fouls", "king_foul_planes": "king_fouls",
               "lost_fresh_planes": "lost_fresh", "lost_role_planes": "lost_roles", "cap_role_planes": "cap_roles",
               "pawn_file_planes": "pawn_files",
               "king_tight_planes": "king_tight", "check_clock_planes": "check_clock",
               "checker_memo_planes": "checker_memo", "own_attack_planes": "own_attacks",
               "king_line_planes": "king_lines", "opp_count_planes": "opp_counts",
               "exposed_planes": "exposed", "ray_hit_planes": "ray_hits", "drop_foul_planes": "drop_fouls",
               "king_tight4_planes": "king_tight4", "home_knight_planes": "home_knights",
               "opp_board_planes": "opp_board", "checkers8_planes": "checkers8",
               "checker_memo8_planes": "checker_memo8", "king_tight6_planes": "king_tight6",
               "hand_total_planes": "hand_total", "king_free_planes": "king_free",
               "opp_seq_planes": "opp_seq", "king_tight9_planes": "king_tight9",
               "move_foul_planes": "move_fouls", "carried_block_planes": "carried_block",
               "empty_fresh_planes": "empty_fresh", "seen_fresh_planes": "seen_fresh",
               "check_resolve_planes": "check_resolve"}
# エラーメッセージに出すフラグの一覧
EXTRA_FLAG_NAMES = " / ".join("--" + f.replace("_", "-") for f in EXTRA_FLAGS)


def add_extra_flags(ap: argparse.ArgumentParser) -> None:
    """v3 以降の入力プレーンの組を選ぶフラグ（widen_planes.py と train_rnad.py で共有）"""
    ap.add_argument("--opp-hand-planes", action="store_true",
                    help="v3: 相手の持ち駒の上界（駒種別 7枚。取られた自駒の数で抑える）を入力に使う")
    ap.add_argument("--opp-foul-planes", action="store_true",
                    help="v3: 相手の反則の時系列（直前の手番 / 王手を受けていた手番 / 受けていない手番の 3枚）を入力に使う")
    ap.add_argument("--king-foul-planes", action="store_true",
                    help="v4: 自玉の移動で反則したマス（1枚。鮮度は反則した手数から）を入力に使う")
    ap.add_argument("--lost-fresh-planes", action="store_true",
                    help="v5: 取られた駒種ごとの、最後に取られた手数からの鮮度（7枚、全面。相手がその駒種をまだ"
                         "持っていそうかの目安）を入力に使う")
    ap.add_argument("--lost-role-planes", action="store_true",
                    help="v5: 取られた駒種ごとのマス（7枚。回数で、薄れない）を入力に使う")
    ap.add_argument("--cap-role-planes", action="store_true",
                    help="v5: 取った駒種ごとのマス（7枚。回数で、薄れない）を入力に使う")
    ap.add_argument("--pawn-file-planes", action="store_true",
                    help="v5: 相手の歩を取った筋（1枚。筋の全マスに回数、薄れない = 相手がその筋に歩を打てる）を入力に使う")
    ap.add_argument("--king-tight-planes", action="store_true",
                    help="v6: 相手玉がいうるマスの締めた版（1枚。相手の駒取り・王手・動いていた駒の手では広げない）を入力に使う。"
                         "元の候補（確定事実の 89番）は読まなくなる（締めた版を含む広い集合で、締めた版がある限り新しい情報が無いため）。"
                         "既存の checkpoint に足すと、89番の列の重みを締めた版の列へ移す")
    ap.add_argument("--check-clock-planes", action="store_true",
                    help="v6: 王手からの手数（6枚、全面。王手をかけた / 受けたことがあるか・最後の王手からの相手の手数・"
                         "そのうち応手でも駒取りでも王手でもない手。手数は 12 で 1）を入力に使う")
    ap.add_argument("--checker-memo-planes", action="store_true",
                    help="v6: 取らずに逃げた王手駒がいたかもしれないマス（1枚。値は 鮮度 ÷ 王手の時点の候補数）を入力に使う")
    ap.add_argument("--own-attack-planes", action="store_true",
                    help="v6: 自駒の利き（2枚。確実な利き = 隣接と桂の跳びの枚数 / 遮られうる利き = 飛び駒の 2マス目以降の枚数。"
                         "3枚で 1）を入力に使う")
    ap.add_argument("--opp-count-planes", action="store_true",
                    help="v6: 相手の手数の合計（4枚、全面。王手をかけてきた手 ÷20・駒を取ってきた手 ÷30・王手をかけながら"
                         "駒を取ってきた手 ÷10・指した手 ÷100。それぞれ上限 1）を入力に使う")
    ap.add_argument("--exposed-planes", action="store_true",
                    help="v6: 相手に位置が伝わっている自駒（2枚。駒を取ったまま動いていない自駒 / 王手をかけた手で動かしたまま"
                         "動いていない自駒。値はその手からの鮮度。相手は取られたマスと王手を審判から知らされる）を入力に使う")
    ap.add_argument("--ray-hit-planes", action="store_true",
                    help="v7: 飛び駒の線の先の確定駒（8枚。正規化した8方向ごとに、自分の飛・角・香・竜・馬のマスへ、自駒の手前"
                         "まで辿って最初に当たる相手の駒が確定したマスまでの距離を (9−距離)/8 で。行動の添字の移動元に答えを"
                         "置くので、幹の受容野が届かない遠い取りも読める）を入力に使う")
    ap.add_argument("--drop-foul-planes", action="store_true",
                    help="v8: 歩以外の打ちの反則の打ち先（2枚。今の手番 / 過去の手番。駒種をまとめる: 歩以外の打ちが反則になる"
                         "原因 = 打ち先に相手の駒がいる・王手を防いでいない はマスだけで決まるため）を入力に使う。v1 の歩以外の"
                         "打ち先 12枚（44〜49番・54〜59番）は読まなくなる（歩の打ち先 43番・53番は読む）。"
                         "既存の checkpoint に足すと、12枚の列の平均を今の手番・過去の手番の列へ移す")
    ap.add_argument("--king-tight4-planes", action="store_true",
                    help="v8: 相手玉がいうるマスの締めた版に規則 4（今の手番の反則で埋まったと分かったマスから直前の相手の1手を"
                         "計算し直す）を足したもの（1枚）を入力に使う。v6 の締めた版（124番）と元の候補（89番）は読まなくなる。"
                         "既存の checkpoint に足すと、元のネットが読んでいた方（124番、なければ 89番）の列の重みを移す")
    ap.add_argument("--home-knight-planes", action="store_true",
                    help="v8: 相手の初期配置の桂の居場所（4枚。2一の桂・8一の桂がいうる枠 {2一,1三,3三,2五,4五} / "
                         "{8一,9三,7三,8五,6五} の中のマスと、それぞれが枠を出たか自分が取ったかもしれないか〔全面〕。枠を出るには "
                         "1七・3七・5七 / 9七・7七・5七 へ跳ぶしかないので、そこが自駒で塞がっていれば枠の中にいると決まる）を入力に使う")
    ap.add_argument("--opp-board-planes", action="store_true",
                    help="v8: 相手の盤上の駒数の下界・上界（14枚。駒種別・全面。下界 = 保有数 − 持ち駒の上界、上界 = 保有数 − "
                         "持ち駒の下界〔取られたら +1、相手が駒を取らない手を指したら −1〕）を入力に使う")
    ap.add_argument("--checkers8-planes", action="store_true",
                    help="v9: 王手駒がいうるマス（1枚。行動マスクの版 8 の推論 = 自駒の遮り・相手が持ちうる駒種・開き王手の元の"
                         "マスの否定で作る。値は 1/候補数）を入力に使う。版 2 の推論の 88番は読まなくなる"
                         "（既存の checkpoint に足すと、88番の列の重みを移す）")
    ap.add_argument("--checker-memo8-planes", action="store_true",
                    help="v9: 取らずに逃げた王手駒がいたかもしれないマス（1枚）を版 8 の推論の候補で作ったものを入力に使う。"
                         "v6 の 131番は読まなくなる（既存の checkpoint に足すと、131番を読んでいれば列の重みを移す）")
    ap.add_argument("--king-tight6-planes", action="store_true",
                    help="v9: 相手玉がいうるマスの締めた版の規則 1〜6（1枚。規則 5 = 居ると分かっている駒を王手の読みに使う、"
                         "規則 6 = 自分の飛び駒が通り抜けたマスに玉はいない）を入力に使う。152番・124番・89番は読まなくなる"
                         "（既存の checkpoint に足すと、元のネットが読んでいた方の列の重みを移す）")
    ap.add_argument("--hand-total-planes", action="store_true",
                    help="v9: 相手の持ち駒の合計の下界・上界（2枚、全面、÷20。下界は取られたら +1・相手が駒を取らない手で −1 を"
                         "合計で数える = 1手で打てるのは1枚。上界は駒種ごとの上界の和）を入力に使う")
    ap.add_argument("--king-free-planes", action="store_true",
                    help="v10: 相手玉がいないと最後に確かめてからの鮮度（1枚。自分の手番の頭ごとに締めた相手玉の候補〔規則 1〜9〕の"
                         "外だったマスを記録し、0.95^相手の手数。今の候補の外は 1、一度も外になっていないマスは 0）を入力に使う")
    ap.add_argument("--opp-seq-planes", action="store_true",
                    help="v10: 相手の直近 8手の種類（24枚、全面。手ごとに駒を取った・王手をかけた・その手番の反則数 ÷ 3）を入力に使う")
    ap.add_argument("--king-tight9-planes", action="store_true",
                    help="v10: 相手玉がいうるマスの締めた版の規則 1〜9（1枚。173番の部分集合）を入力に使う。"
                         "173番・152番・124番・89番は読まなくなる")
    ap.add_argument("--move-foul-planes", action="store_true",
                    help="v11: 過去の手番の盤上の駒の移動の反則を移動元のマスに向きごとに（36枚。[王手中でない手番, 王手中の手番] × "
                         "[向き8つの鮮度, 向き8つの距離 ÷ 8, 桂の2方向の鮮度]。反則した駒が動いた・取られたら消す）を入力に使う")
    ap.add_argument("--carried-block-planes", action="store_true",
                    help="v11: 持ち越した遮り（1枚。原因が間の駒に絞れた飛び駒の反則の間のマスに 1/マス数 × 鮮度）を入力に使う")
    ap.add_argument("--empty-fresh-planes", action="store_true",
                    help="v11: 空と確かめたマスの鮮度（1枚。自駒がいた・通り抜けた・着地したマスに 0.95^手数）を入力に使う")
    ap.add_argument("--seen-fresh-planes", action="store_true",
                    help="v11: 相手の駒を最後に見たマスの鮮度（1枚。自駒を取られたマスと、反則から相手の駒がいると確定した"
                         "マスに 0.95^手数）を入力に使う")
    ap.add_argument("--check-resolve-planes", action="store_true",
                    help="v11: 王手が消える見込み（2枚。王手中だけ、玉以外の駒がそのマスへ行けば王手が消える割合 / 王手駒の"
                         "候補が隣か桂の位置にある割合）を入力に使う")
    ap.add_argument("--king-line-planes", action="store_true",
                    help="v6: 自玉の筋（2枚。8方向に最初の自駒の手前までのマス / その最初の自駒で、先に自駒でないマスが"
                         "続くもの = ピンされうる駒）を入力に使う")


def extras_from_args(args) -> list:
    """フラグで選んだ組の名前。フラグを持たない引数（テストが手で作る Namespace など）は組なし"""
    return sorted(name for flag, name in EXTRA_FLAGS.items() if getattr(args, flag, False))


def widen_weight(w: torch.Tensor, planes: int) -> torch.Tensor:
    c, old, kh, kw = w.shape
    out = torch.zeros((c, planes, kh, kw), dtype=w.dtype, device=w.device)
    out[:, :old] = w
    return out


def widen_checkpoint(ck: dict, planes: int = NUM_PLANES_DEDUCED, extras=None) -> dict:
    """`ck` の入力を `planes` 枚へ広げ、v3 以降なら使う組を `extras` にする（None = 今の組のまま）。
    元と同じ関数のまま（足した列・新しく使う組の列は 0）。組を外す・狭める・何も変わらない指定は止める。

    **別のプレーンを置き換える組**（`model.REPLACES`。`king_tight` → 相手玉の候補の 89番、`drop_fouls` → v1 の歩以外の
    打ち先 12枚、`king_tight4` → 89番か 124番）を足すときだけは同じ関数にならない: 元のプレーンの列の重み（と Adam の状態）を新しい組の列へ移し、元の
    プレーンは読まなくする（`config["drop"]`）。複数の列を1列にまとめるとき（`drop_fouls`）は列の平均を移す。
    広げた直後は「元のプレーンの代わりに新しいプレーンを読む」ネットになる"""
    cfg = ck["config"]
    old = cfg["planes"]
    old_extras = normalize_extras(old, cfg.get("extras", ()))
    new_extras = old_extras if extras is None else normalize_extras(planes, extras)
    if planes < old:
        raise ValueError(f"プレーン数 {old} → {planes} は広げる向きではない")
    if set(old_extras) - set(new_extras):
        raise ValueError(f"入力プレーンの組は外せない（今 {old_extras} → 指定 {new_extras}）")
    if planes == old and new_extras == old_extras:
        raise ValueError(f"プレーン数 {old}・組 {old_extras} のままで、何も変わらない")
    old_drop = sorted(cfg.get("drop", ()))
    off_before = set(unused_planes(old, old_extras, old_drop))
    used_before = [i for i in range(old) if i not in off_before]
    # 新しく読み始める列: 広げた列と、新しく使う組のうち既にあった列
    added = [n for n in new_extras if n not in old_extras]
    fresh = list(range(old, planes)) + [i for n in added for i in range(*_span(n)) if i < old]
    # 足す組が置き換えるプレーン: (読まなくなる列の組, 代わりに読む列)。元のネットが読んでいた列だけ重みを移す
    new_drop = sorted(set(old_drop) | set(default_drop(added)))
    targets = {}
    for n in added:
        for d, k in REPLACES.get(n, ()):
            if d not in old_drop:
                targets.setdefault(EXTRA_PLANES[n][0] + k, []).extend(
                    i for i in DROPPABLE_PLANES[d] if i < old and i not in off_before)
    moved = [(sorted(set(o)), n) for n, o in sorted(targets.items()) if o]
    # 広げた後のネットが読まない列。移した先がそのまま読まない列になることがある（`king_tight` を読んでいないネットに
    # `king_tight` と `king_tight4` を一度に足すと、89番の列は 124番と 152番へ移るが、124番は `king_tight4` が読まなくする）。
    # 読まない列の重みは 0 という約束（`pad_planes` はマスクを外して重みをそのまま写す）なので、最後に 0 にする
    off_after = unused_planes(planes, new_extras, new_drop)

    ck = dict(ck)
    nets = [n for n in NETS if n in ck]
    if not nets:
        raise ValueError(f"ネットの重みが無い（{sorted(ck)}）")
    for name in nets:
        sd = dict(ck[name])
        w = widen_weight(sd[STEM], planes) if planes > old else sd[STEM].clone()
        w[:, fresh] = 0
        src = w.clone()  # 同じ列を2つの組へ移すことがある（v2 に king_tight と king_tight4 を一度に足す）ので、移す前の値から
        for o, n in moved:
            w[:, n] = src[:, o].mean(dim=1)
        for o, _ in moved:
            w[:, o] = 0
        w[:, off_after] = 0
        sd[STEM] = w
        ck[name] = sd
    # Adam の状態: param の順は net.parameters() = state_dict の重みの順（BatchNorm の running 統計を除く）。
    # stem.weight は最初の param。MMD を --init から始めたばかりなど、状態が無ければそのまま
    state0 = (ck.get("opt") or {}).get("state", {}).get(0)
    if state0 is not None and "exp_avg_sq" in state0:
        want = tuple(ck[nets[0]][STEM].shape[:1]) + (old,) + tuple(ck[nets[0]][STEM].shape[2:])
        if tuple(state0["exp_avg"].shape) != want:
            raise ValueError(f"optimizer の最初の状態が stem の形ではない: {tuple(state0['exp_avg'].shape)}")
        opt = {**ck["opt"], "state": dict(ck["opt"]["state"])}
        st = dict(state0)
        avg = widen_weight(st["exp_avg"], planes) if planes > old else st["exp_avg"].clone()
        avg[:, fresh] = 0
        sq = widen_weight(st["exp_avg_sq"], planes) if planes > old else st["exp_avg_sq"].clone()
        mean = st["exp_avg_sq"][:, used_before].mean(dim=1, keepdim=True)
        # 勾配が来ていない出力チャネル（死んだ ReLU）は全体の平均で埋める
        fill = torch.where(mean > 0, mean, st["exp_avg_sq"][:, used_before].mean())
        sq[:, fresh] = fill.expand(-1, len(fresh), -1, -1)
        avg0, sq0 = avg.clone(), sq.clone()
        for o, n in moved:  # 移した列は Adam の状態も一緒に移す（読まなくなった列には勾配が来ない）
            avg[:, n], sq[:, n] = avg0[:, o].mean(dim=1), sq0[:, o].mean(dim=1)
        for o, _ in moved:
            avg[:, o] = 0
        avg[:, off_after] = 0
        st["exp_avg"], st["exp_avg_sq"] = avg, sq
        opt["state"][0] = st
        ck["opt"] = opt
    config = {k: v for k, v in cfg.items() if k not in ("extras", "drop")}
    config["planes"] = planes
    if planes in EXTENDED_PLANES:
        config["extras"] = new_extras
    if new_drop:
        config["drop"] = new_drop
    ck["config"] = config
    return ck


def _span(name: str) -> tuple:
    start, n = EXTRA_PLANES[name]
    return start, start + n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--planes", type=int, default=None,
                    help=f"広げた後のプレーン数（既定: 組のフラグがあればその組が入る最小の版、無ければ {NUM_PLANES_DEDUCED}）")
    add_extra_flags(ap)
    args = ap.parse_args()
    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    flags = extras_from_args(args)
    # フラグの組は今の組に足す（v3 以降の checkpoint に後から足すとき、前に選んだ組を書き直さなくてよい）
    extras = sorted(set(ck["config"].get("extras", ())) | set(flags)) if flags else None
    planes = args.planes or (max(ck["config"]["planes"], planes_for(extras)) if flags else NUM_PLANES_DEDUCED)
    out = widen_checkpoint(ck, planes, extras)
    pathlib.Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.dst)
    print(f"{args.src} → {args.dst}: プレーン {ck['config']['planes']} → {planes}"
          f"{'、組 ' + str(out['config']['extras']) if 'extras' in out['config'] else ''}、step {out.get('step')}")


if __name__ == "__main__":
    main()
