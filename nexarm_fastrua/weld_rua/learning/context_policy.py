"""Conditional continuation from a train-only graph of local motion episodes."""

import torch
from torch import nn
from torch.nn import functional as F

from .context_memory import CUTS


def permutation(count, seed, device):
    # Keep source, appearance, and phase keys fixed, break key -> continuation.
    n = len(CUTS)
    if count % n:
        raise ValueError("Missing donor phases")
    g = torch.Generator().manual_seed(seed)
    phase = torch.arange(n)
    shift = torch.randint(1, n, (count // n, 1), generator=g)
    return (
        ((phase + shift) % n + torch.arange(0, count, n)[:, None]).flatten().to(device)
    )


def batch(q, bank, order, indices, arm):
    key = "local_" if arm == "motion" else ""
    keys = q[key + "match"][indices]
    values = order[keys] if arm == "shuffled" else keys
    context = q["x"][indices]
    visual = q["projection"][q["ids"][indices]]
    evidence = q[key + "scores"][indices]
    path = bank["y"][values]
    return torch.cat([context, visual], 1), evidence, path, arm != "none"


class ContextPolicy(nn.Module):
    """A direct forecast plus a learned, reliability-gated mixture of aligned continuations."""

    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim, 80),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(80, 64),
            nn.SiLU(),
        )
        self.position = nn.Linear(64, 64)
        self.selector = nn.Sequential(
            nn.Linear(64 + 4 + 8, 40), nn.SiLU(), nn.Linear(40, 4)
        )
        self.confidence = nn.Sequential(
            nn.Linear(64 + 12, 32), nn.SiLU(), nn.Linear(32, 4)
        )
        self.register_buffer("steps", torch.arange(1, 33).float().sqrt().view(1, 32, 1))
        self.register_buffer("bands", torch.tensor([0, 1, 1, 1] + [2] * 8 + [3] * 20))

    def forward(self, x, evidence, paths, enabled=True):
        h = self.encoder(x)
        anchor = self.position(h).reshape(-1, 32, 2)
        # Log-spaced scales. Candidate spread is available before the query's next point.
        paths = (paths / self.steps).clamp(-5, 5)
        keyframes = paths[:, :, [0, 3, 11, 31], :].flatten(2)
        feat = torch.cat(
            [h[:, None].expand(-1, evidence.size(1), -1), evidence, keyframes], 2
        )
        logits = self.selector(feat) - 2 * evidence[:, :, :1]
        w = logits.softmax(1)
        mixture = (paths * w[:, :, self.bands, None]).sum(1)
        spread = keyframes.std(1)
        certainty = self.confidence(torch.cat([h, evidence.mean(1), spread], 1))
        gate = (certainty - 1).sigmoid() if enabled else torch.zeros_like(certainty)
        out = anchor + gate[:, self.bands, None] * (mixture - anchor)
        return out * self.steps, gate, w


def loss(pred, y):
    # Fit shape as well as position; no matching against the test suffix.
    t = torch.arange(1, 33, device=y.device).sqrt()[None, :]
    w = 1 / t
    distance = ((pred - y) / t[:, :, None]).norm(dim=-1)

    def velocity(v):
        return torch.diff(F.pad(v, (0, 0, 1, 0)), dim=1)

    dp, dy = velocity(pred), velocity(y)
    vel = (dp - dy).norm(dim=-1)
    speed = (dp.norm(dim=-1) - dy.norm(dim=-1)).abs()
    return ((distance + 0.24 * vel + 0.14 * speed) * w).mean()
