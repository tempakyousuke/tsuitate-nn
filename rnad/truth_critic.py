"""真実の盤面も見る価値ネット（学習時だけの critic）を MMD の A に使う価値があるかを、**方策を固定して**先に見切る診断。

    .venv/bin/python -u rnad/truth_critic.py --weights ../tsuitate-bot/models/rl_distill9_v1.bin \\
        --open-book ../tsuitate-bot/rl_openings_v2.json --open-weight uniform --out out_rnad/truth_critic

背景: 学習の A（GAE、λ 0.5）の分散のおよそ35%は「その局面の V のずれ」で、相手の駒が見えない分は V をいくら学習しても
消えない（分岐の指し継ぎの計測、2026-12-09。`--mmd-vf 2.0` でも loss_v は下がらなかった）。手は観測だけから選ぶので、
真実を見る価値を基準に使っても方策の勾配の期待値は（価値が正しければ）変わらない。
**雑音が必ず減るわけではない**: λ 1 なら予測が良くなった分だけ A の分散が減るが、λ 0.5 の A は隣り合う局面の価値の差が主で、
正しい価値どうしなら差の2乗の1局の合計は観測だけでも真実つきでも同じ（どちらも結果の分散になる）。残る利点は、手の結果が
その手の A に早く表れることなので、雑音の大きさも必ず測る。

本線の学習には触らない。固定したネットの自己対局を毎回新しく集め、critic だけを学習する。腕（どれも固定したネットの幹と
価値の頭の写しから始める。足す入力の畳み込みは 0 で始めるので、最初の出力は元の V と同じ）:

    obs    観測だけ（対照。続けて学習しただけで良くなる分）
    truth  観測 ＋ 真実の相手駒（駒種ごとの 14枚、`VecEnv.truth()`）
    full   truth ＋ 相手の直近の手番の観測（180度回して向きを合わせる。相手が何を知っているか）

真実の駒と相手の観測は critic の入力にだけ使う。方策には渡さない（ここでは方策を学習しない）。

測るもの（学習に使っていない局。局単位の 95%）:
1. 結果の予測の二乗誤差 E(z − v)²。元の V との差 = 新しく説明できた分散（指し継ぎの計測での上限の目安は 0.13）
2. 方策の勾配の雑音。A を腕ごとの価値で作ったときの、局ごとの勾配の分散の和 trΣ を、元の V で作った A と比べる
3. 参考: 勾配の有効 SNR。λ 1・元の V の勾配（偏りの無い基準）への射影から (G·G_mc)² / trΣ を求め、元の V との比を出す
   （比 1.5 = 局数を1.5倍にしたのと同じ目安）。強いネットでは期待勾配が小さく、数千局でも「測れず」になりうるので判定に使わない

判定（回す前に固定）: truth か full のどちらかが、元の V と obs の両方より二乗誤差で 0.04 以上低く（どちらも 95% の下限が 0 より上）、
trΣ の比が 1 以下なら、本線から枝を出す A/B へ進む。満たさなければここで止める。
（`--grad-games 0` で雑音を測っていないときだけは「決められない」。強くなるかは枝の A/B でしか分からない）

途中で止めても同じコマンドで続きから回る（`--out` の checkpoint.pt）。`--eval-only` で評価だけをやり直せる。
"""

import argparse
import copy
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tsuitate_rl  # noqa: E402

import openings  # noqa: E402
from export_weights import fingerprint, read as read_weights  # noqa: E402
from mmd import player_lambda_returns  # noqa: E402
from rnad import collect, legal_log_policy, pack_csr, set_precision  # noqa: E402

ARMS = ("obs", "truth", "full")
JUDGED = ("truth", "full")  # どちらかが門を通れば進む（obs は対照）
TRUTH_PLANES = 14  # 相手駒の駒種（`VecEnv.truth()` の 1〜14。0 = 空き、−1 = 自駒 は観測で分かる）
PLY_BANDS = (0, 30, 60, 90)
MIN_MSE_GAIN = 0.04
MAX_NOISE_RATIO = 1.0
VERDICTS = {"go": "本線から枝を出す A/B へ進む", "stop": "ここで止める",
            "undecided": "決められない（--eval-only で --grad-games を付けて測り直す）"}
# 局の乱数の系列を学習と評価で分ける（評価の局を学習で見ない）
EVAL_SEED = 1_000_000_007


# ---------------------------------------------------------------- critic


class Critic(nn.Module):
    """固定したネットの幹と価値の頭の写し ＋ 足す入力の畳み込み（0 で始める）"""

    def __init__(self, net, arm):
        super().__init__()
        self.arm = arm
        self.net = copy.deepcopy(net)
        for m in (self.net.p1, self.net.p1_bn, self.net.p2):  # 方策の頭は使わない
            m.requires_grad_(False)
        n = extra_planes(arm, net.config["planes"])
        self.extra = nn.Conv2d(n, net.config["channels"], 3, padding=1, bias=False) if n else None
        if self.extra is not None:
            nn.init.zeros_(self.extra.weight)

    def forward(self, obs, extra=None):
        net = self.net
        x = obs if net.in_off is None else obs.masked_fill(net.in_off, 0)
        x = net.stem_bn(net.stem(x))
        if self.extra is not None:
            x = x + self.extra(extra)
        x = torch.relu(x)
        for b in net.blocks:
            x = b(x)
        v = torch.relu(net.v1_bn(net.v1(x))).flatten(1)
        return torch.tanh(net.v_fc2(torch.relu(net.v_fc1(v)))).squeeze(1)


def extra_planes(arm, planes):
    return {"obs": 0, "truth": TRUTH_PLANES, "full": TRUTH_PLANES + planes}[arm]


def last_opponent_row(batch):
    """各行について、同じ局で相手側がその前に最後に記録した行の番号（無ければ −1）。強制の手は行にならないので飛ばす"""
    t, b = batch["t"].numpy(), batch["b"].numpy()
    side = batch["player"][batch["t"], batch["b"]].numpy()
    last = np.full((batch["valid"].shape[1], 2), -1, dtype=np.int64)
    out = np.empty(len(t), dtype=np.int64)
    assert (np.diff(t) >= 0).all()  # collect は時刻の順に積む
    for i in range(len(t)):
        out[i] = last[b[i], 1 - side[i]]
        last[b[i], side[i]] = i
    return torch.from_numpy(out)


def critic_input(batch, rows, arm, device):
    """(観測, 足す入力)。向きはどちらもその行の手番側"""
    obs = batch["obs"][rows].to(device).float()
    if arm == "obs":
        return obs, None
    lab = batch["truth"][rows].to(device).long()
    ex = torch.zeros(len(rows), TRUTH_PLANES + 1, 81, device=device)
    ex.scatter_(1, lab.clamp(min=0)[:, None], 1.0)
    ex = ex[:, 1:].view(-1, TRUTH_PLANES, 9, 9)
    if arm == "full":
        j = batch["opp_row"][rows]
        o = batch["obs"][j.clamp(min=0)].to(device).float().flip(-1, -2)
        o = o * (j >= 0).to(device).view(-1, 1, 1, 1)
        ex = torch.cat([ex, o], 1)
    return obs, ex


@torch.no_grad()
def values(critic, batch, device, chunk=2048):
    n = len(batch["action"])
    return torch.cat([critic(*critic_input(batch, torch.arange(i, min(i + chunk, n)), critic.arm, device)).float().cpu()
                      for i in range(0, n, chunk)])


# ---------------------------------------------------------------- 収集


def collect_games(net, games, seed, open_kw, device):
    torch.manual_seed(seed)
    env = tsuitate_rl.VecEnv(games, seed=seed, auto_reset=False, planes=net.config["planes"], **open_kw)
    batch = collect(env, net, device, truth=True, king_escape=True, compact_legal=True, actor_extras=True)
    batch["opp_row"] = last_opponent_row(batch)
    side = batch["player"][batch["t"], batch["b"]]
    batch["z"] = torch.from_numpy(batch["outcome"])[batch["b"], side].float()  # その行の手番側の勝敗
    return batch


# ---------------------------------------------------------------- 学習


def train_round(critic, opt, batch, v_now, args, device, gen):
    """1回分の batch で epochs × steps 歩。目標は本線の価値と同じ TD(λ)（このcritic 自身の価値で作る）"""
    g = player_lambda_returns(batch, v_now, args.td_lambda)
    n, tot, cnt = len(g), 0.0, 0
    params = [p for p in critic.parameters() if p.requires_grad]
    for _ in range(args.epochs):
        for mb in torch.tensor_split(torch.randperm(n, generator=gen), args.steps):
            opt.zero_grad(set_to_none=True)
            for rows in torch.split(mb, args.chunk):
                v = critic(*critic_input(batch, rows, critic.arm, device))
                loss = ((v - g[rows].to(device)) ** 2).sum() / len(mb)
                loss.backward()
                tot += float(loss.detach()) * len(mb)
            cnt += len(mb)
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            opt.step()
    return tot / cnt


def make_opt(critic, args):
    """写した幹と、0 から始める足した入力とで学習率を分ける"""
    groups = [{"params": [p for p in critic.net.parameters() if p.requires_grad], "base_lr": args.lr}]
    if critic.extra is not None:
        groups.append({"params": list(critic.extra.parameters()), "base_lr": args.extra_lr})
    return torch.optim.Adam(groups, lr=args.lr)


def lr_scale(r, args):
    """前半は一定、後半は 1/10 まで線形に下げる（最後の critic の揺れを均す）"""
    x = max(0.0, (r / max(args.rounds, 1) - 0.5) / 0.5)
    return 1.0 - 0.9 * min(x, 1.0)


# ---------------------------------------------------------------- 方策の勾配


class GradStats:
    """局ごとの方策の勾配を組（block）に分けて積む。勾配そのものは持たず、組 × 腕の和と、腕どうしの内積の和だけ"""

    def __init__(self, names, n_params, blocks):
        self.names, self.K = names, blocks
        self.S = torch.zeros(blocks, len(names), n_params)
        self.C = torch.zeros(blocks, len(names), len(names), dtype=torch.float64)
        self.n = torch.zeros(blocks, dtype=torch.float64)
        self.count = 0

    def add(self, H):
        k = self.count % self.K
        self.S[k] += H.cpu()
        self.C[k] += (H @ H.T).double().cpu()
        self.n[k] += 1
        self.count += 1

    def report(self, base="base", ref="mc"):
        A = len(self.names)
        flat = self.S.reshape(self.K * A, -1)
        gram = torch.zeros(self.K * A, self.K * A, dtype=torch.float64)
        for part in torch.split(flat, 1 << 18, dim=1):
            p = part.double()
            gram += p @ p.T
        gram = gram.view(self.K, A, self.K, A)
        full = self._metrics(gram, list(range(self.K)), base, ref)
        dels = [self._metrics(gram, [j for j in range(self.K) if j != k], base, ref) for k in range(self.K)]
        out = {}
        for a in self.names:
            rec = dict(full[a])
            for key in ("snr_ratio", "tr_ratio"):
                m, xs = rec.pop(f"log_{key}"), [d[a][f"log_{key}"] for d in dels]
                if m is None or any(x is None for x in xs):
                    continue
                x = np.array(xs)
                se = math.sqrt((self.K - 1) / self.K * float(((x - x.mean()) ** 2).sum()))
                rec.update({key: math.exp(m), f"{key}_lo": math.exp(m - 1.96 * se), f"{key}_hi": math.exp(m + 1.96 * se)})
            out[a] = rec
        return out

    def _metrics(self, gram, ks, base, ref):
        SS = gram[ks][:, :, ks].sum((0, 2))
        C, N = self.C[ks].sum(0), float(self.n[ks].sum())
        U = (SS - C) / (N * (N - 1))  # 期待勾配どうしの内積（同じ局の項を除く = 雑音が入らない）
        tr = (C.diag() - SS.diag() / N) / (N - 1)
        r, b = self.names.index(ref), self.names.index(base)
        out = {}
        for i, a in enumerate(self.names):
            g2 = float(U[i, i])
            # 基準の向きへの射影が正のときだけ比を出す（負 = 局が足りず向きが測れていない）
            ok = float(U[i, r]) > 0 and float(U[b, r]) > 0
            out[a] = {"trSigma": float(tr[i]), "G2": g2, "B_noise": float(tr[i]) / g2 if g2 > 0 else None,
                      "dot_mc": float(U[i, r]),
                      "cos_base": float(U[i, b]) / math.sqrt(g2 * float(U[b, b])) if g2 > 0 and U[b, b] > 0 else None,
                      "log_tr_ratio": math.log(float(tr[i] / tr[b])),
                      "log_snr_ratio": (2 * math.log(float(U[i, r]) / float(U[b, r])) - math.log(float(tr[i] / tr[b])))
                      if ok else None}
        return out


def policy_params(net):
    return [p for k, p in net.named_parameters() if not k.startswith(("v1.", "v1_bn.", "v_fc1.", "v_fc2."))]


def game_gradients(net, batch, advs, games, device, stats):
    """局ごとに −Σ A·∇log π(a) を腕ごとに求めて stats に積む（集めた直後 = π = μ なので MMD の PPO の項の勾配と同じ）"""
    params = policy_params(net)
    counts = batch["legal_counts"].long()
    ptr = torch.cumsum(counts, 0) - counts
    order = torch.argsort(batch["b"], stable=True)
    per = torch.bincount(batch["b"], minlength=batch["valid"].shape[1]).tolist()
    for g, rows in enumerate(torch.split(order, per)):
        if g >= games:
            break
        if len(rows) == 0:
            continue
        cols = torch.cat([batch["legal_cols"][ptr[r]:ptr[r] + counts[r]] for r in rows.tolist()])
        idx, pmask, apos = pack_csr(cols, counts[rows], batch["action"][rows])
        idx, pmask, apos = idx.to(device), pmask.to(device), apos.to(device)
        logits, _ = net(batch["obs"][rows].to(device).float())
        lp = legal_log_policy(logits.gather(1, idx), pmask).gather(1, apos[:, None]).squeeze(1)
        H = []
        for i, a in enumerate(advs):
            gr = torch.autograd.grad(-(a[rows].to(device) * lp).sum(), params, retain_graph=i + 1 < len(advs))
            H.append(torch.cat([x.flatten() for x in gr]))
        stats.add(torch.stack(H))


# ---------------------------------------------------------------- 評価


def boot(game, x, reps=2000, seed=0):
    """行の平均の、局単位のブートストラップの 95%"""
    _, inv = np.unique(game, return_inverse=True)
    s, n = np.bincount(inv, weights=x), np.bincount(inv)
    rng = np.random.default_rng(seed)
    m = [s[i].sum() / n[i].sum() for i in (rng.integers(0, len(n), len(n)) for _ in range(reps))]
    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def judge(res):
    """腕ごとの門の合否と、全体の判定。None = 測っていない（不合格とは別）"""
    checks, arm_verdicts = {}, []
    for a in JUDGED:
        m, g = res["mse"][a], res["grad"].get(a, {})
        c = {"二乗誤差（元の V より）": m["gain"][0] >= MIN_MSE_GAIN and m["gain"][1] > 0,
             "二乗誤差（obs より）": m["gain_vs_obs"][0] >= MIN_MSE_GAIN and m["gain_vs_obs"][1] > 0,
             "勾配の雑音": g["tr_ratio"] <= MAX_NOISE_RATIO if "tr_ratio" in g else None}
        checks[a] = c
        arm_verdicts.append("stop" if False in c.values() else "undecided" if None in c.values() else "go")
    return checks, next(v for v in ("go", "undecided", "stop") if v in arm_verdicts)


def curve(log_path, parts=8):
    """学習の途中の「その回の新しい局での二乗誤差が元の V よりどれだけ低いか」を区間ごとに平均した表。
    最後の区間でもまだ伸びていれば、止める判定は学習が足りないせいかもしれない"""
    recs = {}
    for line in open(log_path):
        d = json.loads(line)
        recs[d["round"]] = d  # 落ちて続けたときの重なりは後のほうを使う
    recs = [recs[k] for k in sorted(recs)]
    out = ["学習の途中（学習に使う前の新しい局で、元の V より減った二乗誤差）", "",
           "| 回 | " + " | ".join(ARMS) + " |", "| --- " * (len(ARMS) + 1) + "|"]
    for k in np.array_split(np.arange(len(recs)), min(parts, len(recs))):
        w = [recs[i]["rows"] for i in k]
        out.append(f"| {recs[k[0]]['round']}〜{recs[k[-1]]['round']} | " + " | ".join(
            f"{np.average([recs[i]['mse_base'] - recs[i]['mse_' + a] for i in k], weights=w):+.3f}" for a in ARMS) + " |")
    return "\n".join(out)


def evaluate(net, critics, args, open_kw, device):
    rows = {k: [] for k in ("game", "ply", "z", "base", *critics)}
    names = ["base", "mc", *critics]
    stats = GradStats(names, sum(p.numel() for p in policy_params(net)), args.blocks) if args.grad_games else None
    adv_sd = {a: [] for a in names}
    for p in policy_params(net):
        p.requires_grad_(True)
    done = 0
    while done < args.eval_games:
        m = min(args.games, args.eval_games - done)
        batch = collect_games(net, m, EVAL_SEED + args.seed * 100_003 + done, open_kw, device)
        v = {"base": batch["v_actor"].float(), **{a: values(c, batch, device, args.chunk) for a, c in critics.items()}}
        adv = {a: player_lambda_returns(batch, x, args.gae_lambda) - x for a, x in v.items()}
        adv["mc"] = player_lambda_returns(batch, v["base"], 1.0) - v["base"]
        rows["game"].append(batch["b"].numpy() + done)
        rows["ply"].append(batch["escape_ply"].numpy())
        rows["z"].append(batch["z"].numpy())
        for a, x in v.items():
            rows[a].append(x.numpy())
        for a in names:
            adv_sd[a].append(adv[a].numpy())
        if stats is not None and done < args.grad_games:
            game_gradients(net, batch, [adv[a] for a in names], args.grad_games - done, device, stats)
        done += m
        print(f"評価 {done}/{args.eval_games} 局", flush=True)
    r = {k: np.concatenate(x) for k, x in rows.items()}
    se = {a: (r["z"] - r[a]) ** 2 for a in ("base", *critics)}
    res = {"games": done, "rows": len(r["z"]), "mse": {}, "bands": {},
           "adv_sd": {a: float(np.concatenate(x).std()) for a, x in adv_sd.items()},
           "grad_games": stats.count if stats else 0, "grad": stats.report() if stats else {}}
    for a in ("base", *critics):
        res["mse"][a] = {"mse": float(se[a].mean())}
        if a != "base":
            res["mse"][a]["gain"] = boot(r["game"], se["base"] - se[a])
            res["mse"][a]["gain_vs_obs"] = boot(r["game"], se["obs"] - se[a])
    for i, lo in enumerate(PLY_BANDS):
        hi = PLY_BANDS[i + 1] if i + 1 < len(PLY_BANDS) else 10 ** 9
        k = (r["ply"] >= lo) & (r["ply"] < hi)
        if k.any():
            res["bands"][str(lo)] = {"rows": int(k.sum()), **{a: float(se[a][k].mean()) for a in se}}
    res["checks"], res["verdict"] = judge(res)
    return res


def show(res):
    f = lambda t: f"{t[0]:+.3f}（{t[1]:+.3f}〜{t[2]:+.3f}）"
    out = [f"## 評価（{res['games']}局・{res['rows']}行、勾配 {res['grad_games']}局）", "",
           "| 価値 | 二乗誤差 | 元の V より減った分（95%） | obs より減った分（95%） | A の標準偏差 | 勾配の雑音 trΣ の比（95%） | 有効 SNR の比（95%） | B_noise |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for a, m in res["mse"].items():
        g = res["grad"].get(a, {})
        ratio = lambda k: f"{g[k]:.2f}（{g[k + '_lo']:.2f}〜{g[k + '_hi']:.2f}）" if k in g else "測れず"
        bn = f"{g['B_noise']:.0f}" if g.get("B_noise") else "–"
        out.append(f"| {'元の V' if a == 'base' else a} | {m['mse']:.3f} | {f(m['gain']) if 'gain' in m else '–'} | "
                   f"{f(m['gain_vs_obs']) if 'gain' in m else '–'} | {res['adv_sd'][a]:.3f} | {ratio('tr_ratio')} | {ratio('snr_ratio')} | {bn} |")
    names = list(res["mse"])
    out += ["", "手数帯（受理手）ごとの二乗誤差", "", "| 手数 | 行 | " + " | ".join(names) + " |", "| --- " * (len(names) + 2) + "|"]
    out += [f"| {lo}〜 | {b['rows']} | " + " | ".join(f"{b[a]:.3f}" for a in names) + " |" for lo, b in res["bands"].items()]
    out += ["", *[f"- {'測れず' if ok is None else '○' if ok else '×'} {k}" for a, c in res["checks"].items()
                for k, ok in [(f"{a}: {k}", ok) for k, ok in c.items()]],
            "", f"**判定: {VERDICTS[res['verdict']]}**"]
    return "\n".join(out)


# ---------------------------------------------------------------- 全体


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="固定するネット（TSRLPV01）")
    ap.add_argument("--open-book", default="", help="序盤を 100%% 強制する定跡（空 = 強制しない）")
    ap.add_argument("--open-weight", choices=["category", "line", "uniform"], default="uniform")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=400, help="収集と学習の回数")
    ap.add_argument("--games", type=int, default=256, help="1回に集める局数")
    ap.add_argument("--steps", type=int, default=8, help="1周の Adam の歩数")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4, help="写した幹の学習率（3e-4 以上は学習の初めに元の V より悪くなった）")
    ap.add_argument("--extra-lr", type=float, default=3e-4, help="足した入力の畳み込みの学習率（1e-3 では full が学習の初めに大きく悪くなった）")
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--td-lambda", type=float, default=0.8, help="価値の目標の λ（本線と同じ）")
    ap.add_argument("--gae-lambda", type=float, default=0.5, help="評価で A を作る λ（本線と同じ）")
    ap.add_argument("--eval-games", type=int, default=2048)
    ap.add_argument("--grad-games", type=int, default=1024, help="勾配を測る局数（評価の局の先頭から。0 = 測らない）")
    ap.add_argument("--blocks", type=int, default=16, help="勾配の誤差を出す局の組の数")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--device", default="auto")
    return ap.parse_args(argv)


# 途中から続けるときに変わっていてはいけない設定
RESUME_KEYS = ("rounds", "games", "steps", "epochs", "lr", "extra_lr", "max_grad_norm", "td_lambda", "open_weight", "seed")


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    set_precision("tf32")  # 本線の学習と同じ
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    net = read_weights(args.weights).to(device).eval()
    net.requires_grad_(False)
    open_kw, book_sha = {}, ""
    if args.open_book:
        book = openings.load_book(args.open_book, args.open_weight)
        open_kw, book_sha = openings.env_kwargs(book, 1.0), book.sha256
    cond = {**{k: getattr(args, k) for k in RESUME_KEYS}, "weights": fingerprint(args.weights), "book": book_sha}

    critics = {a: Critic(net, a).to(device).eval() for a in ARMS}
    for c in critics.values():
        c.net.requires_grad_(True)
        for m in (c.net.p1, c.net.p1_bn, c.net.p2):
            m.requires_grad_(False)
    opts = {a: make_opt(c, args) for a, c in critics.items()}
    start, ck_path = 0, out / "checkpoint.pt"
    if ck_path.exists():
        ck = torch.load(ck_path, map_location=device, weights_only=True)
        diff = {k: (ck["cond"].get(k), v) for k, v in cond.items() if ck["cond"].get(k) != v}
        if diff:
            raise SystemExit(f"{ck_path} と設定が違う: {diff}（別の --out にする）")
        for a in ARMS:
            critics[a].load_state_dict(ck["critics"][a])
            opts[a].load_state_dict(ck["opts"][a])
        start = ck["round"]
        print(f"{ck_path} の {start} 回から続ける", flush=True)
    elif args.eval_only:
        raise SystemExit(f"--eval-only には {ck_path} が要る")

    def save(r):
        tmp = ck_path.with_suffix(".tmp")
        torch.save({"round": r, "cond": cond, "critics": {a: c.state_dict() for a, c in critics.items()},
                    "opts": {a: o.state_dict() for a, o in opts.items()}}, tmp)
        os.replace(tmp, ck_path)

    for r in range(start, 0 if args.eval_only else args.rounds):
        t0 = time.time()
        batch = collect_games(net, args.games, args.seed * 100_003 + r, open_kw, device)
        t1 = time.time()
        # 学習に使う前に、この batch での予測を記録する（毎回新しい局なので、そのまま検証になる）
        rec = {"round": r, "rows": len(batch["z"]), "lr": args.lr * lr_scale(r, args),
               "mse_base": float(((batch["z"] - batch["v_actor"]) ** 2).mean())}
        for a, c in critics.items():
            v = values(c, batch, device, args.chunk)
            rec[f"mse_{a}"] = float(((batch["z"] - v) ** 2).mean())
            for g in opts[a].param_groups:
                g["lr"] = g["base_lr"] * lr_scale(r, args)
            # ミニバッチの並びは腕によらず同じ
            gen = torch.Generator().manual_seed(args.seed * 100_003 + r)
            rec[f"loss_{a}"] = train_round(c, opts[a], batch, v, args, device, gen)
        rec.update(collect_sec=round(t1 - t0, 2), train_sec=round(time.time() - t1, 2))
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(" ".join(f"{k}={v:.4g}" for k, v in rec.items()), flush=True)
        if (r + 1) % args.save_every == 0 or r + 1 == args.rounds:
            save(r + 1)

    res = evaluate(net, critics, args, open_kw, device)
    res["cond"] = cond
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    text = show(res) + "\n\n" + curve(out / "log.jsonl")
    (out / "report.md").write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
