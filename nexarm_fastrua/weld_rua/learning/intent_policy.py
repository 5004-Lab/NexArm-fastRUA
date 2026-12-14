"""Intent-guided continuation in the progress-aligned local frame."""

import torch
from torch import nn
from torch.nn import functional as F

from .intent_memory import CUTS

GROUPS = ("intent", "shuffled", "none", "noIntent", "noTiming", "noExtent")


def permute(bank, seed):
    # Wrong key-to-future links, while preserving source-block exclusions.
    n = len(bank["x"])
    g = torch.Generator().manual_seed(seed)
    offsets = torch.randint(1, len(CUTS), (n // len(CUTS), 1), generator=g)
    j = torch.arange(n).reshape(-1, len(CUTS))
    return (j[:, :1] + (j + offsets) % len(CUTS)).flatten().to(bank["x"].device)


def build_inputs(q, bank, permutation, arm):
    key = q["key"]
    if arm == "shuffled":
        key = permutation[key]
    stage = F.one_hot(bank["event"][key].long(), 3).float()
    trace = bank["y"][key]
    trace = trace / (trace.norm(dim=-1).amax(2, keepdim=True) / 2.5).clamp_min(
        1
    ).unsqueeze(-1)
    return q["x"], q["init"], q["match"], trace, stage, bank["direction"][key]


class IntentDecoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.history = nn.Sequential(
            nn.Linear(dim, 80),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(80, 48),
            nn.SiLU(),
        )
        self.plan = nn.Linear(48, 8 * 5)
        self.rank = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1))
        self.adjust = nn.Sequential(
            nn.Linear(48 + 5 + 2, 32), nn.SiLU(), nn.Linear(32, 5)
        )
        self.direct = nn.Linear(48, 16)
        self.speed = nn.Linear(48, 8)
        self.mix = nn.Linear(48, 3)
        self.register_buffer("ramp", torch.arange(1, 9).view(1, 8, 1).float() / 8)
        self.register_buffer("frac", torch.arange(1, 5).view(1, 1, 4, 1).float() / 4)

    def forward(self, x, init, evidence, trace, phases, vectors, *, arm):
        hidden = self.history(x)
        graph = arm != "none"
        timed = arm not in ("noTiming", "noIntent")
        intent = arm != "noIntent"
        initial = self.plan(hidden).view(-1, 8, 5)
        align = (initial[:, None, :, :2].tanh() * vectors).sum(-1)
        agree = (initial[:, None, :, 2:].softmax(-1) * phases).sum(-1)
        scores = self.rank(evidence).squeeze(-1) - 2.5 * evidence[:, :, 0]
        scores = scores[:, :, None] + (align * intent + agree * timed) * 1.4
        weight = scores.softmax(1) * float(graph)
        hints = torch.cat([vectors, phases], dim=-1)
        context = (weight[:, :, :, None] * hints).sum(1)
        z = self.adjust(
            torch.cat(
                [
                    hidden[:, None].expand(-1, 8, -1),
                    context,
                    init[:, None].expand(-1, 8, -1),
                ],
                2,
            )
        )
        heading = initial[:, :, :2] + z[:, :, :2] + context[:, :, :2] * 1.5
        phases = initial[:, :, 2:] + z[:, :, 2:] + context[:, :, 2:]
        # Heading, direction change and low speed intervene in the path before scoring.
        prob = phases.softmax(-1)
        previous = torch.cat([init[:, None], heading[:, :-1].tanh()], dim=1)
        vector = heading.tanh() - timed * prob[:, :, 1:2] * previous
        step = (
            vector
            * self.speed(hidden).sigmoid()[:, :, None]
            * (1 - timed * prob[:, :, 2:3])
        )
        integration = step.cumsum(1)
        # Interpolate the eight knots only for the two parametric components.
        # The donor branch retains the within-segment timings.
        guide = (weight.repeat_interleave(4, dim=2)[:, :, :, None] * trace).sum(1)
        mix = self.mix(hidden).sigmoid()[:, None, :]
        knots = self.direct(hidden).view(-1, 8, 2) * self.ramp.sqrt()
        knots = (
            knots * (1 - 0.5 * mix[:, :, 0:1]) + intent * integration * mix[:, :, 1:2]
        )
        before = F.pad(knots[:, :-1], (0, 0, 1, 0))
        smooth = (
            before[:, :, None] + self.frac * (knots - before)[:, :, None]
        ).reshape(-1, 32, 2)
        pred = smooth + guide * (0.3 + 0.7 * mix[:, :, 2:])
        return pred, heading, phases, weight


def objective(output, y, heading, event, wh, rot, scale, arm):
    pred, vector, phase, _ = output

    def plane(x):
        return (x @ rot.transpose(1, 2)) / wh[:, None]

    pos = plane(pred)
    target = plane(y)
    dist = (pos - target).norm(dim=2)
    # Robust weighting prevents one barely moving history dominating the fit.
    weights = (scale / 0.025).clamp(0.12, 3)
    extent = (pos.norm(dim=2).amax(1) - target.norm(dim=2).amax(1)).abs()
    point = dist.mean(1) + 0.35 * dist[:, -1]
    if arm != "noExtent":
        point = point + 0.23 * extent
    loss = (weights * point).mean()
    if arm != "noIntent":
        loss = loss + 0.32 * F.mse_loss(vector, heading)
    if arm not in ("noIntent", "noTiming"):
        loss = loss + 0.28 * F.cross_entropy(
            phase.flatten(0, 1), event.flatten().long()
        )
    return loss
