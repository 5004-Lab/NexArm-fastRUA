"""Predict action timing and relative speed before integrating the next 32 displacements."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .phase_study import PhasePolicy, phase_loss
from .stage_memory import CONTEXT_END


def allocate(scores, share):
    """Allocate predicted duration to likely slow steps. Use the same schedule at inference."""
    n = scores.size(1)
    ranks = scores.argsort(dim=1, descending=True, stable=True).argsort(dim=1)
    count = (share * n).round()
    hard = (ranks < count[:, None]).float()
    # Soft surrogate only in the backward pass.
    soft = scores.sigmoid()
    return hard + (soft - soft.detach())


class StagePolicy(PhasePolicy):
    def __init__(self, base, n_features):
        super().__init__(base, n_features)
        self.context = nn.Sequential(
            nn.Linear(8 + 8 * 3, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU()
        )
        self.primitives = nn.Sequential(nn.Linear(12, 24, bias=False), nn.Tanh())
        self.duration = nn.Sequential(nn.Linear(56, 24), nn.SiLU(), nn.Linear(24, 1))
        self.action = nn.Sequential(
            nn.Linear(32 + 24 + 5 + 4, 48), nn.SiLU(), nn.Linear(48, 6)
        )
        # Initial occupancy prior; all arms learn duration from the same labels.
        nn.init.constant_(self.duration[-1].bias, math.log(0.2 / 0.8))

    def forward(self, visual, x, stat, g, guide):
        raw = super().forward(visual, x, stat, g, guide[:, :, :2])
        obs = guide[:, :, 2:CONTEXT_END]
        prior = self.primitives(guide[:, :, CONTEXT_END:])
        context = self.context(
            torch.cat([stat, obs.mean(1), obs[:, -5:].mean(1), obs[:, -1]], 1)
        )
        share = (
            self.duration(torch.cat([context, prior.mean(1)], 1)).flatten().sigmoid()
        )
        delta = F.pad(raw, (0, 0, 1, 0)).diff(dim=1)
        unit = obs[:, :, 6:7].clamp_min(1e-6)
        relative = delta / unit
        step = torch.cat(
            [
                relative.detach().asinh(),
                relative.detach().norm(dim=-1, keepdim=True).log1p(),
                guide[:, :, :2].asinh(),
            ],
            -1,
        )
        features = torch.cat(
            [
                context[:, None].expand(-1, 32, -1),
                prior,
                step,
                self.phase[None, :, :4].expand(len(x), -1, -1),
            ],
            -1,
        )
        out = self.action(features)
        logits = out[:, :, :3]
        score = logits[:, :, 2] - torch.logsumexp(logits[:, :, :2], dim=-1)
        # Preserve some of the baseline's timing, especially around the first turn.
        score = score - 0.32 * step[:, :, 2]
        slow = allocate(score, share)
        turn = logits[:, :, :2].softmax(-1)[:, :, 1]
        moving = (1 - turn) * F.softplus(out[:, :, 3]) + turn * F.softplus(out[:, :, 4])
        speed = slow * (0.43 * out[:, :, 5].sigmoid()) + (1 - slow) * (0.56 + moving)
        # Blend the stage-dependent speed with the raw decoder to retain local dynamics.
        length = relative.norm(dim=-1)
        speed = slow * speed + (1 - slow) * (0.55 * speed + 0.45 * length)
        stepvec = F.normalize(relative, dim=-1, eps=0.08) * speed[:, :, None] * unit
        path = stepvec.cumsum(1)
        return path, raw, logits, share, speed, x[:, -1] - x[:, -2], unit[:, :, 0]


def stage_loss(output, target, limit):
    path, raw, logits, share, speed, last, unit = output
    delta = F.pad(target, (0, 0, 1, 0)).diff(dim=1)
    norm = delta.norm(dim=-1)
    before = torch.cat([last[:, None], delta[:, :-1]], 1)
    size = norm * before.norm(dim=-1)
    turn = ((delta * before).sum(-1) < 0.5 * size) & (size > 1e-10)
    slow = norm <= limit
    stage = torch.where(slow, 2, turn.long())
    ce = F.cross_entropy(logits.transpose(1, 2), stage)
    # The label is integrated over actual timestamps. The query only uses prefix timing.
    fraction = (slow * limit).sum(1) / limit.sum(1).clamp_min(1e-8)
    duration = F.smooth_l1_loss(share, fraction, beta=0.04)
    pace = F.smooth_l1_loss(torch.log1p(speed), torch.log1p(norm / unit), beta=0.25)
    measured = F.pad(path, (0, 0, 1, 0)).diff(dim=1).norm(dim=-1)
    estimated = torch.sigmoid((limit - measured) / (0.12 * unit + 1e-6))
    occupancy = (estimated * limit).sum(1) / limit.sum(1).clamp_min(1e-8)
    return (
        phase_loss(path, target, limit)
        + 0.35 * phase_loss(raw, target, limit)
        + 0.36 * ce
        + 1.8 * duration
        + 0.35 * pace
        + 0.55 * F.l1_loss(occupancy, fraction)
    )
