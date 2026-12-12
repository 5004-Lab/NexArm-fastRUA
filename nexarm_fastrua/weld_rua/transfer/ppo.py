"""Residual PPO in a non-actuating local tracking simulator.

Latencies and biases are randomized nuisance parameters, not measurements from
a physical arm. Same random draws are used for baseline and policy evaluation.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from ..experience.motion import SCALE, N, feature_mask, features
from ..files import digest, load_rows, save
from ..learning.train import record

UNIT = (0.014, 0.005, 0.006, 0.036, 0.035)
OBS = 5 * 3 + 3


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.Linear(64, 5)
        self.value = nn.Linear(64, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)
        self.log_std = nn.Parameter(torch.full((5,), -1.1))

    def forward(self, state):
        h = self.net(state)
        return Normal(self.actor(h), self.log_std.clamp(-3.0, -0.2).exp()), self.value(h).squeeze(-1)


def inputs(rows):
    q = torch.tensor([r["reference"] for r in rows], dtype=torch.float32)
    regions = torch.tensor([r["region"] for r in rows], dtype=torch.float32)
    mask = torch.tensor([r["mask"] for r in rows], dtype=torch.float32)
    if q.shape != (len(rows), N, 5) or not torch.isfinite(q).all():
        raise ValueError("invalid trajectory")
    return q, regions, mask


@torch.no_grad()
def rollout(
    net, rows, seed, learn=False, skill_weight=1.0, feedback="phase", observe=None, response=None
):
    if feedback not in ("terminal", "phase", "end") or not 0 <= skill_weight < float("inf"):
        raise ValueError("无效的经验反馈模式")
    ref, region, mask = inputs(rows)
    n = len(rows)
    gen = torch.Generator().manual_seed(seed)
    unit = ref.new_tensor(UNIT)
    # First-order local servo. Domain variation is per episode.
    alpha = 0.52 + torch.rand((n, 1), generator=gen) * 0.29
    if response is not None:
        if not 0.4 <= response <= 0.95:
            raise ValueError("仿真响应系数无效")
        alpha.fill_(response)
    bias = (torch.rand((n, 5), generator=gen) - 0.5) * 0.26
    noise = torch.randn(ref.shape, generator=gen) * 0.012
    pos, previous = ref[:, 0].clone(), torch.zeros_like(ref[:, 0])
    history = [pos]
    if observe is not None:
        observe(0, pos, previous, alpha)
    states, actions, values, log_probs, rewards = [], [], [], [], []
    for i in range(1, N):
        phase = ref[:, i, :1]
        diff = (ref[:, i - 1] - pos) / unit
        velocity = (ref[:, i] - ref[:, i - 1]) / unit
        active = (phase > region[:, :1]).float()
        if feedback != "terminal":
            active *= (phase <= region[:, 1:]).float()
        state = torch.cat([diff * mask, velocity * mask, previous, phase, alpha, active], 1)
        if net:
            dist, value = net(state)
            raw = dist.sample() if learn else dist.loc
            correction = torch.tanh(raw) * 1.6 * mask
            states.append(state)
            actions.append(raw)
            values.append(value)
            log_probs.append(dist.log_prob(raw).sum(-1))
        else:
            correction = torch.zeros_like(previous)
        delta = alpha * (ref[:, i] - pos + (correction + bias + noise[:, i]) * unit)
        pos = pos + delta
        # Drop unmeasured axes from the reward. Never infer metric targets from missing channels.
        tracking = (((pos - ref[:, i]) / unit).square() * mask).sum(-1) / mask.sum(-1)
        control = (correction - previous).square().mean(-1)
        rewards.append(-3.0 * tracking - 0.018 * control - 0.005 * correction.square().mean(-1))
        if feedback == "phase":
            # Feedback for progress, weaving and tool-axis rates, and local
            # amplitude. The policy sees the model reference only. It never sees
            # an expert target or the demonstration used for offline evaluation.
            rate_err = (delta / unit - velocity).square()
            speed_cost = (rate_err * mask).sum(-1) / mask.sum(-1)
            lateral = ((pos[:, 1].abs() - ref[:, i, 1].abs()) / unit[1]).square()
            rewards[-1] -= skill_weight * (0.6 + active[:, 0]) * (0.6 * speed_cost + 0.28 * lateral)
        previous = correction
        history.append(pos)
        if observe is not None:
            observe(i, pos, correction * unit, alpha)
    actual = torch.stack(history, dim=1)
    skill = (features(actual, region) - features(ref, region)).abs() / ref.new_tensor(SCALE)
    fm = feature_mask(mask)
    skill = (skill.mean(1) * fm).sum(-1) / fm.sum(-1).clamp_min(1)
    rewards[-1] -= skill_weight * 10.0 * skill
    if "target_features" in rows[0]:
        goal = ref.new_tensor([r["target_features"] for r in rows])
        gap = (features(actual, region) - goal).abs() / ref.new_tensor(SCALE)
        gap = (gap.mean(1) * fm).sum(-1) / fm.sum(-1).clamp_min(1)
        rewards[-1] -= skill_weight * 10.0 * gap
    reward = torch.stack(rewards)
    errors = ((actual - ref)[:, :, :3] * mask[:, None, :3]).norm(dim=-1).mean(1)
    scores = {
        "ade": float(errors.mean()),
        "feature_mae": float(skill.mean()),
        "reward": float(reward.sum(0).mean()),
    }
    if "target_features" in rows[0]:
        scores.update(prior_mae=float(gap.mean()))
    if not learn:
        return scores, actual
    value = torch.stack(values)
    gae = torch.zeros_like(value)
    carry = 0.0
    for k in reversed(range(N - 1)):
        delta = reward[k] - value[k] + (0.98 * value[k + 1] if k < N - 2 else 0.0)
        carry = delta + 0.98 * 0.94 * carry
        gae[k] = carry
    return scores, (
        torch.cat(states),
        torch.cat(actions),
        torch.cat(log_probs),
        gae.flatten(),
        (gae + value).flatten(),
    )


def update(net, opt, training):
    states, actions, old, advantages, targets = training
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
    for _ in range(4):
        for idx in torch.randperm(len(states)).split(256):
            dist, v = net(states[idx])
            ratio = (dist.log_prob(actions[idx]).sum(-1) - old[idx]).exp()
            surrogate = torch.minimum(advantages[idx] * ratio, advantages[idx] * ratio.clamp(0.8, 1.2))
            loss = (
                -surrogate.mean()
                + 0.25 * F.smooth_l1_loss(v, targets[idx])
                - 0.002 * dist.entropy().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.7, error_if_nonfinite=True)
            opt.step()


def attach_priors(rows, folder):
    """Construct a feature target from training operators only, excluding self."""
    from ..experience.graph import validate_pairs

    truth = load_rows(folder / "demonstrations.jsonl")
    validate_pairs(truth)
    db = {r["id"]: r for r in truth}
    ctx = torch.tensor([r["region"] for r in truth], dtype=torch.float32)
    vals = features(torch.tensor([r["q"] for r in truth], dtype=torch.float32), ctx)
    for p in rows:
        r = db[p["id"]]
        if any(r[k] != p[k] for k in ("split", "kind", "geometry", "pair", "side", "region", "mask")):
            raise ValueError("轨迹来源不符")
        pool = [
            j
            for j, t in enumerate(truth)
            if t["split"] == "train"
            and t["operator"] != r["operator"]
            and t["geometry"] == r["geometry"]
            and t["condition"] == r["condition"]
            and all(not m or k for k, m in zip(t["mask"], r["mask"]))
        ]
        if not pool:
            raise ValueError("没有可比的训练示范")
        p["target_features"] = vals[pool].median(dim=0).values.tolist()
        p["prior_ids"] = [truth[j]["id"] for j in pool]


def fit(
    source: Path, out: Path, iterations=80, seed=81, skill_weight=1.0, feedback="phase", knowledge=None
):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rows = load_rows(source)
    if knowledge is not None:
        attach_priors(rows, knowledge)
    train, val, test = ([r for r in rows if r["split"] == k] for k in ("train", "val", "test"))
    if not all([train, val, test]) or iterations <= 0:
        raise ValueError("需要三组独立的模型预测")
    if len({r["id"] for r in rows}) != len(rows) or len({r["kind"] for r in rows}) != 1:
        raise ValueError("样本重复或来源类别混合")
    if {row["split"] for row in rows} != {"train", "val", "test"}:
        raise ValueError("未知数据分组")
    if any(not all(row["mask"][:3]) for row in rows):
        raise ValueError("三维迁移需具备实测空间监督或仿真空间轨迹，禁止补零升维")
    if any(
        len({row["split"] for row in rows if row["pair"] == pid}) > 1
        for pid in {r["pair"] for r in rows}
    ):
        raise ValueError("配对跨集合")
    net = Residual()
    opt = torch.optim.Adam(net.parameters(), lr=0.0016)
    best, selected = -math.inf, None
    for i in range(iterations):
        batch = [train[j] for j in torch.randint(len(train), (32,))]
        score, training = rollout(net, batch, seed + i, True, skill_weight, feedback)
        update(net, opt, training)
        val_score, _ = rollout(net, val, 9124, skill_weight=skill_weight, feedback=feedback)
        record(out, {"iteration": i + 1, "train": score, "validation": val_score})
        if val_score["reward"] > best:
            best, selected = val_score["reward"], i + 1
            state = copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    torch.save(net.state_dict(), out / "residual.pt")
    before, baseline = rollout(None, test, 71236, skill_weight=skill_weight, feedback=feedback)
    after, corrected = rollout(net, test, 71236, skill_weight=skill_weight, feedback=feedback)
    predicted = [
        dict(**r, baseline=b.tolist(), corrected=c.tolist())
        for r, b, c in zip(test, baseline, corrected)
    ]
    save(out / "rollouts.jsonl", predicted, lines=True)
    info = {
        "selected": selected,
        "seed": seed,
        "iterations": iterations,
        "skill_weight": skill_weight,
        "before": before,
        "after": after,
        "episodes": 32 * iterations,
        "heldout": len(test),
        "scope": "first-order-local-simulator",
        "feedback": feedback,
        "predictions_sha256": digest(source),
        "prior_sha256": digest(knowledge / "demonstrations.jsonl") if knowledge else None,
    }
    save(out / "result.json", info)
    return info
