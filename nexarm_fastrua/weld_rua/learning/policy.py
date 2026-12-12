"""Shared differentiable modules for graph-conditioned continuous actions."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..experience.graph import INPUT_SIZE, RELATIONS
from ..experience.motion import (
    SCALE,
    N,
    basis,
    feature_mask,
    features,
    paired_difference,
)


class RelationalLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.kernel = nn.Parameter(torch.randn(2 * len(RELATIONS), dim, dim) * 0.07)
        self.self_loop = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, edges):
        neighbours = torch.matmul(edges, x.unsqueeze(1))
        messages = torch.matmul(neighbours, self.kernel).sum(1)
        return self.norm(x + F.silu(messages + self.self_loop(x)))


class KnowledgeEncoder(nn.Module):
    """Two relational graph convolutions, retaining context, rule and feature tokens."""

    def __init__(self, dim=48):
        super().__init__()
        self.project = nn.Linear(INPUT_SIZE, dim)
        self.layers = nn.ModuleList(RelationalLayer(dim) for _ in range(2))

    def forward(self, x, adj):
        h = self.project(x)
        for layer in self.layers:
            h = layer(h, adj)
        return torch.stack((h[:, 0], h[:, 1], h[:, 3], h[:, -7:].mean(1)), dim=1)


class SplinePolicy(nn.Module):
    """Output is seam-local position plus two tool-axis angles, not joint commands."""

    def __init__(self, controls=32, dim=48):
        super().__init__()
        self.encoder = KnowledgeEncoder(dim)
        self.vision = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 5)),
            nn.Flatten(),
            nn.Linear(240, dim),
        )
        self.fusion = nn.Sequential(
            nn.Linear(dim * 5 + 2, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU()
        )
        self.head = nn.Linear(128, controls * 5)
        self.modulation = nn.Linear(128, controls * 5)
        self.time = nn.Linear(128, 1)
        self.register_buffer("matrix", basis(controls))
        self.register_buffer("t", torch.linspace(0, 1, N))
        self.register_buffer("scale", torch.tensor([0.12, 0.03, 0.05, 0.2, 0.2]))

    def forward(self, tokens, pixels, region, vlm=None, details=False):
        visual = self.vision(pixels)
        if vlm is not None:
            visual = visual + vlm
        h = self.fusion(torch.cat([tokens.flatten(1), visual, region], dim=1))
        # Smooth coefficient gating keeps the result a cubic B-spline.
        k = self.matrix.shape[1]
        x = torch.linspace(0, 1, k, device=h.device)
        mask = (
            torch.sigmoid((x - region[:, :1]) * 40) - torch.sigmoid((x - region[:, 1:]) * 40)
        ).unsqueeze(-1)
        control = self.head(h).view(-1, k, 5) + mask * self.modulation(h).view(-1, k, 5)
        curve = (self.matrix @ control) * self.scale
        s = self.t + curve[:, :, 0] * 4 * self.t * (1 - self.t)
        result = torch.cat([s.unsqueeze(-1), curve[:, :, 1:]], -1), self.time(h).squeeze(-1)
        if details:
            return *result, control * self.scale
        return result


def masked_mean(values, observed):
    return (values * observed).sum() / observed.sum().clamp_min(1)


def losses(q, log_time, batch):
    gt, mask, region = batch["q"], batch["mask"], batch["region"]
    scale = q.new_tensor([0.1, 0.02, 0.05, 0.2, 0.2])
    diff = (q - gt) / scale
    mse = masked_mean(diff.square().mean(dim=1), mask)
    tangent = masked_mean(diff.diff(dim=1).square().mean(dim=1), mask)
    timing = F.smooth_l1_loss(log_time, batch["duration"].log())
    traj = mse + 0.2 * tangent + 0.1 * timing
    observed = feature_mask(mask[::2] * mask[1::2])
    delta = paired_difference(features(q, region)) - paired_difference(features(gt, region))
    exp = masked_mean(
        F.smooth_l1_loss(delta / q.new_tensor(SCALE), torch.zeros_like(delta), reduction="none"),
        observed,
    )
    return traj, exp
