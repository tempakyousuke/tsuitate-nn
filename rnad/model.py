"""方策・価値ネット（DeepNash 路線。tsuitate-bot の docs/rl-deepnash-design.md）。

入力は tsuitate-bot の `rl::encode`（[86, 9, 9]、手番側を先手向きに正規化）、
方策の出力は `rl::action` と同じ並び（[139, 9, 9] を平らにした 11,259、種類×81＋マス）。

Rust 側（`src/rl/policy_net.rs`）が同じ計算を手書きで持つので、層の種類は
3×3/1×1 畳み込み・BatchNorm（書き出し時に畳み込みへ畳み込む）・ReLU・残差・全結合・tanh
だけにとどめる。層を足したら Rust 側と `export_weights.py` も直すこと。
"""

import torch
import torch.nn as nn

NUM_PLANES = 86
# エンコーダ v2（tsuitate-bot の `rl::encode::NUM_PLANES_DEDUCED`）: v1 の 86枚の後ろに観測から確定する事実を5枚。
# v2 の観測の前半は v1 と同じなので、v1 のネットは v2 の観測の先頭 86枚だけを読めばよい（trunk が切る）
NUM_PLANES_DEDUCED = 91
# エンコーダ v3（tsuitate-bot の `rl::encode::NUM_PLANES_V3` / `EXTRA_PLANE_GROUPS`、2026-11-08）: v2 の後ろに、観測と
# 自分側の情報だけで決まる事実を2組。**並びは固定**で、どの組を使うかはネットの `config["extras"]` が持つ。
# 使わない組は入力を 0 にしてから stem に通す（stem のその列は 0 のまま動かない = 書き出した重みでも列が 0 なので、
# Rust 側は組の選び方を知らずに v3 の観測を全部書けばよい）。並びが固定なので、組の選び方が違うネットどうし
# （錨・リーグ）も同じ観測を読める。v1・v2 のネットは先頭だけを読む（trunk が切る）
NUM_PLANES_V3 = 101
# エンコーダ v4（tsuitate-bot の `rl::encode::NUM_PLANES_V4`）: v3 の後ろに1枚。組の扱いは v3 と同じで、v3 のネットは
# v4 の観測の先頭を読む（v3 の実験の checkpoint をそのまま使える）
NUM_PLANES_V4 = 102
# エンコーダ v5（tsuitate-bot の `rl::encode::NUM_PLANES_V5`、2026-11-17）: v4 の後ろに、取った駒・取られた駒の
# 一覧を4組 22枚。組の扱いは v3 と同じ
NUM_PLANES_V5 = 124
# エンコーダ v6（tsuitate-bot の `rl::encode::NUM_PLANES_V6`、2026-11-23）: v5 の後ろに、安く作れる確定事実と集計を
# 7組 18枚（締めた相手玉の候補・王手からの手数・逃げた王手駒の候補・自駒の利き・自玉の筋・相手の手数の合計・
# 相手に位置が伝わっている自駒）。1組ずつ効きを確かめずにまとめて足す（tsuitate-bot の docs/rl-deepnash-design.md の v6）。
# 組の扱いは v3 と同じ
NUM_PLANES_V6 = 142
# エンコーダ v7（tsuitate-bot の `rl::encode::NUM_PLANES_V7`、2026-11-27）: v6 の後ろに「飛び駒の線の先の確定駒」を1組 8枚。
# 方策の行動は「移動元 × 方向・距離」なので、取る先の情報は幹の畳み込みで移動元まで運ぶ必要がある。実測では信号が
# 1マスごとに4〜5割ずつ減り、飛車で6〜7マス・角で4〜5マスより先の確定駒には取る手のロジットが反応しなかった
# （tsuitate-bot の docs/rl-deepnash-design.md の v7）ので、答えを移動元のマスに直接置く。組の扱いは v3 と同じ
NUM_PLANES_V7 = 150
# エンコーダ v8（tsuitate-bot の `rl::encode::NUM_PLANES_V8`、2026-11-30）: v7 の後ろに「歩以外の打ちの反則」を1組 2枚
# （今の手番 / 過去の手番）。v1 の反則の組は打ち先を駒種7つに分けて持つが、歩以外の打ちが反則になる原因（打ち先に相手の駒が
# いる / 王手中に王手を防いでいない）はマスだけで決まり、駒種が意味を持つのは打ち歩詰めのある歩だけ。そこで歩以外の6駒種を
# 1枚にまとめる（tsuitate-bot の docs/rl-deepnash-design.md の v8）。組の扱いは v3 と同じで、使うネットは v1 の歩以外の
# 打ち先 12枚を読まない（`REPLACES`）。もう1組は締めた相手玉の候補に規則 4（今の手番の反則で埋まったと分かったマスから
# 直前の相手の1手を計算し直す。tsuitate-bot の `KingCandidatesTight` の規則 1〜4）を足した1枚。v6 の `king_tight`（124番）は
# 学習済みのネットが規則 1〜3 で読んでいるので変えず、別の1枚にした。使うネットは 124番と 89番を読まない。
# 3組目は相手の初期配置の桂の居場所（tsuitate-bot の `rl::home_knight`）の4枚: [2一の桂がいうる枠の中のマス,
# 8一の桂がいうる枠の中のマス, 2一の桂が枠の外かもしれない（全面）, 8一の桂が枠の外かもしれない（全面）]。
# 枠は {2一, 1三, 3三, 2五, 4五}（8一の桂は {8一, 9三, 7三, 8五, 6五}）で、枠を出るには 1七・3七・5七（9七・7七・5七）へ
# 跳ぶしかないので、そこが自駒で塞がっていれば桂は枠の中にいると決まる。
# 4組目は相手の盤上の駒数の14枚: [下界 ×7, 上界 ×7]（駒種別・成りは戻す・全面、÷その駒種の総数）。下界 = 保有数 − 持ち駒の
# 上界、上界 = 保有数 − 持ち駒の下界（取られたら +1、相手が駒を取らない手を指したら −1）
NUM_PLANES_V8 = 171
# エンコーダ v9（tsuitate-bot の `rl::encode::NUM_PLANES_V9`、2026-12-11）: v8 の後ろに、既存の確定事実を新しい推論で作り直した
# 3枚と、相手の持ち駒の合計の2枚。v8 までのプレーンは学習済みのネットが読んでいるので中身を変えず、別のプレーンに置く。
# - `checkers8`: 王手駒がいうるマス（88番）を行動マスクの版 8 の推論で（自駒の遮り・相手が持ちうる駒種・開き王手の元の
#   マスの否定）。使うネットは 88番を読まない
# - `checker_memo8`: 逃げた王手駒の候補（131番）を同じ推論で。使うネットは 131番を読まない
# - `king_tight6`: 締めた相手玉の候補の規則 1〜6（規則 5 = 居ると分かっている駒を王手の読みに使う、規則 6 = 自分の飛び駒が
#   通り抜けたマスに玉はいない）。使うネットは 152番・124番・89番を読まない
# - `hand_total`: 相手の持ち駒の合計の [下界, 上界]（全面、÷20 で 1 に張り付く）。下界は「取られたら +1、相手が駒を
#   取らない手を指したら −1」を合計で数える（1手で打てるのは1枚なので、駒種ごとの下界の和以上）
NUM_PLANES_V9 = 176
# エンコーダ v10（tsuitate-bot の `rl::encode::NUM_PLANES_V10`、2026-12-13）: v9 の後ろに、過去の情報を2組と、玉の候補を1組。
# - `king_free`: 相手玉がいないと最後に確かめてからの鮮度（1枚）。自分の手番の頭ごとに締めた相手玉の候補（規則 1〜9）の外だった
#   マスを記録し、0.95^(その時点からの相手の手数)。今の候補の外は 1、一度も外になっていないマスは 0。玉の候補は相手が指すたびに
#   1マス広がるので、一度外になったマスの情報が消える。それを残す
# - `opp_seq`: 相手の直近 8手の種類（24枚、全面）。k 手前ごとに [駒を取った, 王手をかけた, その手番の反則数 ÷ 3]
# - `king_tight9`（2026-12-14 追加）: 締めた相手玉の候補の規則 1〜9（規則 7 = 玉が動いたなら玉のほかは動いていないので空と
#   分かったマスは空のまま、規則 8 = 打ち歩詰めのありえない歩打ちの反則も占有の証拠、規則 9 = 通り抜けたマスに合駒は入って
#   いない）。使うネットは 173番・152番・124番・89番を読まない
NUM_PLANES_V10 = 202
# エンコーダ v11（tsuitate-bot の `rl::encode::NUM_PLANES_V11`、2026-12-21）: v10 の後ろに、過去の移動の反則を2組。
# - `move_fouls`: 過去の手番の盤上の駒の移動の反則を移動元のマスに、向きごとに（36枚）。v1 の過去の反則は移動元と移動先を
#   別々の面に重ねるので、どの移動元とどの移動先が同じ反則かが分からなかった。組は [王手中でない手番, 王手中の手番] ×
#   [向き8つの鮮度, 向き8つの距離 ÷ 8, 桂の2方向の鮮度]。反則した駒が動いた・取られたら消す
# - `carried_block`: 原因が「間に相手の駒がいる」に絞れた飛び駒の反則の間のマス（1枚、1/マス数 × 鮮度）。王手中の反則は、
#   同じ手番の受理手が移動先の駒を取り、その駒が自玉に確かに利いていたときだけ（両王手は除けないので「ほぼ確実」）
NUM_PLANES_V11 = 239
# エンコーダ v12（tsuitate-bot の `rl::encode::NUM_PLANES_V12`、2026-12-25）: v11 の後ろに、確かめたマスの記憶を2組と、王手が
# 消える見込みを1組。
# - `empty_fresh`: 空と確かめたマスの鮮度（1枚）。自分の着手が受理されるたびに、直前に自駒がいた・通り抜けた・着地したマスを
#   記録し、0.95^(それからの相手の手数)。いま自駒がいるマスは 1。取られた・相手の駒がいると確定したら 0 に戻す
# - `seen_fresh`: 相手の駒を最後に見たマスの鮮度（1枚）。自駒を取られたマスと、反則から相手の駒がいると確定したマス
# - `check_resolve`: 王手が消える見込み（2枚、王手中だけ）。王手駒の候補を同じ重みで平均した [玉以外の駒がそのマスへ行けば
#   王手が消える割合, 候補が自玉の隣か桂の位置にある割合（全面）]
NUM_PLANES_V12 = 243
# 組を持てるネットのプレーン数
EXTENDED_PLANES = (NUM_PLANES_V3, NUM_PLANES_V4, NUM_PLANES_V5, NUM_PLANES_V6, NUM_PLANES_V7, NUM_PLANES_V8,
                   NUM_PLANES_V9, NUM_PLANES_V10, NUM_PLANES_V11, NUM_PLANES_V12)
EXTRA_PLANES = {
    "opp_hand": (91, 7),  # 案3: 相手の持ち駒の上界（駒種別）
    "opp_fouls": (98, 3),  # 案4: 相手の反則の時系列（直前の手番 / 王手を受けていた手番 / 受けていない手番）
    "king_fouls": (101, 1),  # v4: 自玉の移動で反則したマス（鮮度は反則した手数から）
    "lost_fresh": (102, 7),  # v5: 取られた駒種ごとの、最後に取られた手数からの鮮度（全面）
    "lost_roles": (109, 7),  # v5: 取られた駒種ごとのマス（回数。薄れない）
    "cap_roles": (116, 7),  # v5: 取った駒種ごとのマス（回数。薄れない）
    "pawn_files": (123, 1),  # v5: 相手の歩を取った筋（筋の全マスに回数。薄れない）
    "king_tight": (124, 1),  # v6: 相手玉がいうるマス（締めた版。相手の駒取り・王手・動いていた駒で絞る）
    "check_clock": (125, 6),  # v6: 王手からの手数（かけた / 受けた × あるか・相手の手数・そのうち自由な手。全面）
    "checker_memo": (131, 1),  # v6: 取らずに逃げた王手駒がいたかもしれないマス（鮮度 ÷ 候補数）
    "own_attacks": (132, 2),  # v6: 自駒の利き（確実な利きの枚数 / 遮られうる利きの枚数）
    "king_lines": (134, 2),  # v6: 自玉の筋（最初の自駒の手前まで / ピンされうる自駒）
    # v6: 相手の手数の合計（全面）。王手をかけてきた手（÷20）/ 駒を取ってきた手（÷30）/ 王手かつ駒取り（÷10）/ 指した手（÷100）
    "opp_counts": (136, 4),
    # v6: 相手に位置が伝わっている自駒（駒を取ったまま動いていない / 王手をかけた手で動かしたまま動いていない。値は鮮度）
    "exposed": (140, 2),
    # v7: 飛び駒の線の先の確定駒（正規化した8方向ごとに、自分の飛び駒のマスへ、自駒の手前まで辿って最初に当たる
    # 「相手の駒がいると確定したマス」までの距離を (9 − 距離) / 8 で。方向の並びは行動の方向と同じ）
    "ray_hits": (142, 8),
    # v8: 歩以外の打ちの反則の打ち先（今の手番 = 1 / 過去の手番 = 鮮度。v1 の駒種別の打ち先 6駒種のマスごとの最大）。
    # 歩の打ち先は v1 の 43番・53番のまま読む
    "drop_fouls": (150, 2),
    # v8: 相手玉がいうるマス（締めた版の規則 4 込み。124番の部分集合）
    "king_tight4": (152, 1),
    # v8: 相手の初期配置の桂の居場所（2一の桂・8一の桂のいうる枠の中のマス、それぞれが枠の外かもしれないか）
    "home_knights": (153, 4),
    # v8: 相手の盤上の駒数の下界・上界（駒種別）
    "opp_board": (157, 14),
    # v9: 王手駒がいうるマス（行動マスクの版 8 の推論。値は 1/候補数。88番の部分集合）
    "checkers8": (171, 1),
    # v9: 逃げた王手駒がいたかもしれないマス（版 8 の推論。値は 鮮度 ÷ 候補数。131番の部分集合）
    "checker_memo8": (172, 1),
    # v9: 相手玉がいうるマス（締めた版の規則 1〜6。152番の部分集合）
    "king_tight6": (173, 1),
    # v9: 相手の持ち駒の合計の下界・上界（全面、÷20）
    "hand_total": (174, 2),
    # v10: 相手玉がいないと最後に確かめてからの鮮度（規則 1〜9 の候補の外だった時点から）
    "king_free": (176, 1),
    # v10: 相手の直近 8手の種類（[駒を取った, 王手をかけた, 反則数 ÷ 3] × 8、全面）
    "opp_seq": (177, 24),
    # v10: 相手玉がいうるマス（締めた版の規則 1〜9。173番の部分集合）
    "king_tight9": (201, 1),
    # v11: 過去の移動の反則（[王手中でない, 王手中] × [鮮度 ×8, 距離 ×8, 桂の鮮度 ×2]、移動元のマス）
    "move_fouls": (202, 36),
    # v11: 持ち越した遮り（原因が間の駒に絞れた飛び駒の反則の間のマス、1/マス数 × 鮮度）
    "carried_block": (238, 1),
    # v12: 空と確かめたマスの鮮度
    "empty_fresh": (239, 1),
    # v12: 相手の駒を最後に見たマスの鮮度
    "seen_fresh": (240, 1),
    # v12: 王手が消える見込み（玉以外の駒がそのマスへ行けば消える割合 / 王手駒の候補が隣か桂の位置にある割合）
    "check_resolve": (241, 2),
}
# **組を使うと読まなくなるプレーン**（2026-11-23）。`king_tight`（締めた相手玉の候補）は確定事実の 89番（相手玉が
# いうるマス）の部分集合で、締めた版がある限り 89番は相手玉の位置について新しい情報を持たない。残すと、同じ値の
# 手番で勾配を分け合い、既存のネットを広げたときは 89番に付いた重みが残って締めた版へ移りにくい。そこで
# `king_tight` を使うネットは 89番を読まない（入力を 0 にする。`config["drop"]`）。**観測の並びは変えない**ので、
# 89番を読むネット（v2〜v5 の相手・錨・パネル）は同じ観測をそのまま読める。`config["drop"]` を持たないネットは
# これまでどおり全部読む（`pad_planes` が作る「入る組を全部読む」ネットも、drop は空）
#
# `drop_fouls`（v8）も同じ形で、v1 の反則の組の歩以外の打ち先（今の手番 44〜49番・過去の手番 54〜59番）を読まない。
# 読まないプレーンの名前 → プレーンの番号（複数のこともある）
# `king_tight4`（v8）は 124番（`king_tight_v6`。v6 の組 `king_tight` と同じプレーン）と 89番を読まない。
# 読まないプレーンの名前 → プレーンの番号（複数のこともある）
DROPPABLE_PLANES = {"king_wide": (89,), "drop_roles": tuple(range(44, 50)), "past_drop_roles": tuple(range(54, 60)),
                    "king_tight_v6": (124,), "checkers_v2": (88,), "checker_memo_v6": (131,), "king_tight4_v8": (152,),
                    "king_tight6_v9": (173,)}
# 組の名前 → その組を使うと読まなくなるプレーン: (名前, 代わりに読む組の中のプレーンの番号) の列
# （`widen_planes` が重みを移すときの対応。同じプレーンへ移す列が複数あれば、元のネットが読んでいた列の平均を移す）
REPLACES = {"king_tight": (("king_wide", 0),), "drop_fouls": (("drop_roles", 0), ("past_drop_roles", 1)),
            "king_tight4": (("king_wide", 0), ("king_tight_v6", 0)),
            # v9: 新しい推論の版は元のプレーンの代わりに読む（`checker_memo_v6` / `king_tight4_v8` は v6 / v8 の組の中の
            # プレーンで、`king_tight_v6` と同じ扱い）
            "checkers8": (("checkers_v2", 0),), "checker_memo8": (("checker_memo_v6", 0),),
            "king_tight6": (("king_wide", 0), ("king_tight_v6", 0), ("king_tight4_v8", 0)),
            # v10: 規則 1〜9 の玉の候補は規則 1〜6 の版（v9 の組の中のプレーン）の代わりにも読む
            "king_tight9": (("king_wide", 0), ("king_tight_v6", 0), ("king_tight4_v8", 0), ("king_tight6_v9", 0))}
NUM_ACTION_KINDS = 139


def planes_for(extras) -> int:
    """組 `extras` を入れられる最小のプレーン数（組が無ければ v2）"""
    need = max((s + n for name, (s, n) in EXTRA_PLANES.items() if name in set(extras or ())), default=0)
    if need == 0:
        return NUM_PLANES_DEDUCED
    return min(p for p in EXTENDED_PLANES if p >= need)


def normalize_extras(planes: int, extras) -> list:
    """v3 以降のネットが使う組の名前（並べ替え済み）。v1・v2 のネットは組を持てない。
    組はネットのプレーン数に収まっていること（v4 の組は v3 のネットには入らない）"""
    extras = sorted(set(extras or ()))
    unknown = set(extras) - set(EXTRA_PLANES)
    if unknown:
        raise ValueError(f"知らない入力プレーンの組: {sorted(unknown)}（{sorted(EXTRA_PLANES)} のどれか）")
    if extras and planes not in EXTENDED_PLANES:
        raise ValueError(f"入力プレーンの組 {extras} は v3 以降（{EXTENDED_PLANES}枚）のネットだけが持てる（planes {planes}）")
    over = [n for n in extras if sum(EXTRA_PLANES[n]) > planes]
    if over:
        raise ValueError(f"入力プレーンの組 {over} は {planes}枚のネットに入らない（{planes_for(over)}枚が要る）")
    return extras


def default_drop(extras) -> list:
    """組 `extras` を新しく使うネットが読まなくなるプレーンの名前（`REPLACES`）"""
    return sorted({d for n in extras or () for d, _ in REPLACES.get(n, ())})


def normalize_drop(planes: int, drop) -> list:
    """読まないプレーンの名前（並べ替え済み）"""
    drop = sorted(set(drop or ()))
    unknown = set(drop) - set(DROPPABLE_PLANES)
    if unknown:
        raise ValueError(f"知らない読まないプレーン: {sorted(unknown)}（{sorted(DROPPABLE_PLANES)} のどれか）")
    over = [n for n in drop if max(DROPPABLE_PLANES[n]) >= planes]
    if over:
        raise ValueError(f"読まないプレーン {over} は {planes}枚のネットに無い")
    return drop


def unused_planes(planes: int, extras, drop=None) -> list:
    """ネットが使わない入力プレーンの番号（v3 以降で選ばなかった組と、`drop` のプレーン）。昇順。
    `drop` を省くと、組から決まる既定（`default_drop`）= `PolicyValueNet(…, extras)` で作ったネットと同じ"""
    drop = default_drop(extras) if drop is None else drop
    off = {i for n in normalize_drop(planes, drop) for i in DROPPABLE_PLANES[n]}
    if planes in EXTENDED_PLANES:
        extras = normalize_extras(planes, extras)
        off |= {i for name, (s, n) in EXTRA_PLANES.items()
                if name not in extras and s + n <= planes for i in range(s, s + n)}
    return sorted(off)


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return torch.relu(x + y)


class PolicyValueNet(nn.Module):
    def __init__(self, channels: int = 64, blocks: int = 6, planes: int = NUM_PLANES, extras=(), drop=None):
        """`drop` = 読まないプレーンの名前（`DROPPABLE_PLANES`）。省くと組から決まる既定（`king_tight` を使うなら
        元の相手玉の候補を読まない）。checkpoint・重みのヘッダから作るときは保存された値をそのまま使う（`from_config`）"""
        super().__init__()
        extras = normalize_extras(planes, extras)
        drop = normalize_drop(planes, default_drop(extras) if drop is None else drop)
        self.config = {"planes": planes, "channels": channels, "blocks": blocks}
        if planes in EXTENDED_PLANES:
            self.config["extras"] = extras
        if drop:  # 無いときはキーを足さない（これまでの checkpoint・重みのヘッダと同じ形のまま）
            self.config["drop"] = drop
        self.stem = nn.Conv2d(planes, channels, 3, padding=1, bias=False)
        # 使わない入力プレーン（v3 以降で選ばなかった組と、読まないプレーン）。入力を 0 にするので stem のその列には勾配が来ず、
        # 0 で始めた列は 0 のまま（書き出した重みも 0）。state_dict には入れない（config から作り直せる）
        off = unused_planes(planes, extras, drop)
        if off:
            mask = torch.zeros(planes, dtype=torch.bool)
            mask[off] = True
            self.register_buffer("in_off", mask.view(1, planes, 1, 1), persistent=False)
            with torch.no_grad():
                self.stem.weight[:, off] = 0
        else:
            self.in_off = None
        self.stem_bn = nn.BatchNorm2d(channels)
        self.blocks = nn.ModuleList(ResBlock(channels) for _ in range(blocks))
        # 方策: 1×1 で 32ch → 1×1 で 139 種
        self.p1 = nn.Conv2d(channels, 32, 1, bias=False)
        self.p1_bn = nn.BatchNorm2d(32)
        self.p2 = nn.Conv2d(32, NUM_ACTION_KINDS, 1, bias=True)
        # 価値: 1×1 で 4ch → 全結合 128 → 1 → tanh
        self.v1 = nn.Conv2d(channels, 4, 1, bias=False)
        self.v1_bn = nn.BatchNorm2d(4)
        self.v_fc1 = nn.Linear(4 * 81, 128)
        self.v_fc2 = nn.Linear(128, 1)

    def trunk(self, x):
        """幹（stem と残差ブロック）の出力 [B, channels, 9, 9]。補助ヘッドはここから読む。
        入力のプレーンがネットより多いとき（v2 の観測を v1 のネットへ）は先頭だけを使う"""
        planes = self.config["planes"]
        if x.shape[1] > planes:
            x = x[:, :planes]
        if self.in_off is not None:
            x = x.masked_fill(self.in_off, 0)
        x = torch.relu(self.stem_bn(self.stem(x)))
        for b in self.blocks:
            x = b(x)
        return x

    @classmethod
    def from_config(cls, config: dict) -> "PolicyValueNet":
        """checkpoint の `config`（や重みファイルのヘッダ）からネットの形を作る（v3 以降の組の選び方も含む）"""
        return cls(config["channels"], config["blocks"], config["planes"], config.get("extras", ()),
                   drop=config.get("drop", ()))

    def forward(self, x):
        return self.heads(self.trunk(x))

    def heads(self, x):
        """幹の出力 → (方策のロジット, 価値)"""
        p = torch.relu(self.p1_bn(self.p1(x)))
        logits = self.p2(p).flatten(1)  # [B, 139*81]、種類×81＋マス
        v = torch.relu(self.v1_bn(self.v1(x))).flatten(1)
        v = torch.tanh(self.v_fc2(torch.relu(self.v_fc1(v)))).squeeze(1)
        return logits, v


def inference_net(config: dict) -> PolicyValueNet:
    """推論にだけ使うネット（重みを後から書き込む、または初期値の乱数で手が変わらないネット）を、
    **グローバルの乱数（CPU）を消費せずに**作る。形は `config`（`PolicyValueNet.from_config` と同じ）。

    `PolicyValueNet` の初期化は CPU のグローバル乱数を引く。checkpoint から乱数状態を戻した後でリーグの相手や
    パネルのネットを作ると、その分だけ続く対局のサンプリングがずれ、同じ seed・設定でも中断なしの学習と
    再開した学習が一致しなくなる。初期化で引いた乱数の状態を元に戻す（作られるネットの初期値は同じ）"""
    with torch.random.fork_rng(devices=[]):
        return PolicyValueNet.from_config(config)


NUM_TRUTH_CLASSES = 15


class TruthHead(nn.Module):
    """**真実の盤面を予測する補助ヘッド**（tsuitate-bot の docs/rl-deepnash-design.md「中盤の信号」の改善案1）。

    幹の出力から、手番側から見た各マスの相手駒（空き + 駒種14 = 15クラス。ラベルは
    `tsuitate_rl.VecEnv.truth()`）を予測する。学習の補助損失にだけ使い、**ネットの書き出しには入らない**
    （`PolicyValueNet` の外に持つので、`export_weights`・Rust の推論・凍結版は変わらない）。
    1×1 畳み込みはマスを区別しないので、マスごとのバイアス（事前）を足す
    """

    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv = nn.Conv2d(channels, NUM_TRUTH_CLASSES, 1)
        self.sq_bias = nn.Parameter(torch.zeros(81, NUM_TRUTH_CLASSES))

    def forward(self, x):
        return self.conv(x).flatten(2).transpose(1, 2) + self.sq_bias  # [B, 81, 15]


NUM_MOVE_CLASSES = 12


class ClassValueHead(nn.Module):
    """**手の区分ごとの期待値を予測する補助ヘッド**（2026-11-24。`--aux-class`）。

    幹の出力から、手の区分（tsuitate-bot の `rl::move_class`。玉を動かす・守りを固める・確定した駒を取りに行く・
    王手を狙う・逃げる・寄せの準備・当たりをかける・その他の平時8区分と、王手中の4区分）ごとに「その区分の手を
    指したときの価値」を出す（価値の頭と同じ形で、出力が12本）。学習は指した手の区分の出力だけを価値の目標へ
    合わせる。補助損失にだけ使い、**ネットの書き出しには入らない**（`TruthHead` と同じく `PolicyValueNet` の外に持つ）
    """

    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv = nn.Conv2d(channels, 4, 1, bias=False)
        self.bn = nn.BatchNorm2d(4)
        self.fc1 = nn.Linear(4 * 81, 128)
        self.fc2 = nn.Linear(128, NUM_MOVE_CLASSES)

    def forward(self, x):
        h = torch.relu(self.bn(self.conv(x))).flatten(1)
        return torch.tanh(self.fc2(torch.relu(self.fc1(h))))  # [B, 12]


NUM_KING_ESCAPE = 8


class KingEscapeHead(nn.Module):
    """**自玉の逃げ場を当てる補助ヘッド**（2026-11-27。`--aux-escape`）。

    幹の出力から、手番側の玉の周り8マス（tsuitate-bot の `KING_ESCAPE_NAMES` = 手番側から見た前左・前・前右・左・右・
    後左・後・後右）それぞれについて「真実の盤面で玉がそこへ動けるか」のロジットを出す（多ラベルの二値分類）。
    盤外と自駒のマスはラベル −1 で数えない（自駒は観測から分かるので、実質は「そのマスに相手の利きがあるか」の推定）。
    補助損失にだけ使い、**ネットの書き出しには入らない**（`ClassValueHead` と同じく `PolicyValueNet` の外に持つ）
    """

    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv = nn.Conv2d(channels, 4, 1, bias=False)
        self.bn = nn.BatchNorm2d(4)
        self.fc1 = nn.Linear(4 * 81, 128)
        self.fc2 = nn.Linear(128, NUM_KING_ESCAPE)

    def forward(self, x):
        h = torch.relu(self.bn(self.conv(x))).flatten(1)
        return self.fc2(torch.relu(self.fc1(h)))  # [B, 8] のロジット


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """マスク外を -inf 相当にする（softmax・argmax・交差エントロピーの前に通す）"""
    return logits.masked_fill(~mask, -1e9)
