"""方策とは別に持つ価値ネット（critic）。学習のときに A を計算するためだけに使い、書き出す重み・本番の推論には入らない。

腕（入力）:
    obs    観測だけ
    truth  観測 ＋ 真実の相手駒（駒種ごとの 14枚、`VecEnv.truth()`）
    full   truth ＋ 相手の直近の手番の観測（180度回して向きを合わせる。相手が何を知っているか）

真実は critic の入力にだけ使い、方策の入力には渡さない。使う側: `mmd.MMDLearner`（`--critic obs|truth`）と、方策を固定した
見切りの診断 `truth_critic.py`（3つとも）。
"""

import copy

import torch
import torch.nn as nn

TRUTH_PLANES = 14  # 相手駒の駒種（`VecEnv.truth()` の 1〜14。0 = 空き、−1 = 自駒 は観測で分かる）


class Critic(nn.Module):
    """`net` の幹と価値の頭の写し ＋ 足す入力の畳み込み（最初の層の出力に加える）。

    extra_init: "zero" = 足す畳み込みを 0 から始める（最初の出力は `net` の価値と同じ。育ったネットから始めるとき）/
    "random" = 普通の初期値（ゼロから一緒に育てるとき。ほかの入力と同じ扱い）"""

    def __init__(self, net, arm, extra_init="zero"):
        super().__init__()
        self.arm = arm
        self.net = copy.deepcopy(net)
        self.net.requires_grad_(True)
        for m in (self.net.p1, self.net.p1_bn, self.net.p2):  # 方策の頭は使わない
            m.requires_grad_(False)
        n = extra_planes(arm, net.config["planes"])
        self.extra = nn.Conv2d(n, net.config["channels"], 3, padding=1, bias=False) if n else None
        if self.extra is not None and extra_init == "zero":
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

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]


def extra_planes(arm, planes):
    return {"obs": 0, "truth": TRUTH_PLANES, "full": TRUTH_PLANES + planes}[arm]


def critic_input(batch, rows, arm, device):
    """(観測, 足す入力)。向きはどちらもその行の手番側。full は `batch["opp_row"]`（相手の直近の行、無ければ −1）も使う"""
    rows = rows.to(batch["obs"].device)  # 観測をデバイスに置いてある（MMDLearner の device_batch）なら添字も送る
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
    """batch の全行の価値（CPU の [N]）"""
    n = len(batch["action"])
    if n == 0:
        return torch.zeros(0)
    return torch.cat([critic(*critic_input(batch, torch.arange(i, min(i + chunk, n)), critic.arm, device)).float().cpu()
                      for i in range(0, n, chunk)])
