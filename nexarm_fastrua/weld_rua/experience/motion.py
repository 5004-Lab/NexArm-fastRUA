"""The same differentiable, dimensionless features are used in all three stages."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.interpolate import BSpline

N = 81
CHANNELS = ("progress", "lateral", "height", "work_angle", "travel_angle")
FEATURES = ("advance", "amplitude", "frequency", "dwell", "height", "work_angle", "travel_angle")
FEATURE_NAMES = ("推进速率", "横向幅度", "相对频率", "停留比例", "相对高度", "工作角", "前进角")
PHASES = ("before", "during", "after")
# Weights specify relative units, not physical limits.
SCALE = (1.0, 0.02, 8.0, 0.25, 0.05, 0.25, 0.25)


def resample(time, values, count=N):
    t, a = np.asarray(time, float), np.asarray(values, float)
    if (
        t.ndim != 1
        or len(t) < 12
        or a.ndim != 2
        or len(t) != len(a)
        or not np.isfinite(t).all()
        or not np.isfinite(a).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("时间必须严格递增，轨迹至少 12 帧，禁止缺失或非有限值")
    return np.column_stack([np.interp(np.linspace(t[0], t[-1], count), t, v) for v in a.T])


def relative_xy(t, xy):
    xy = np.asarray(xy, float)
    x, y = xy[-1] - xy[0]
    if x * x + y * y < 1e-9:
        raise ValueError("缺少可分辨的参考方向")
    local = (xy - xy[0]) @ np.array([[x, -y], [y, x]]) / (x * x + y * y)
    return resample(t, local)


def basis(controls=32, count=N):
    if not 4 <= controls <= count:
        raise ValueError("invalid spline dimensions")
    knots = np.r_[np.zeros(3), np.linspace(0, 1, controls - 2), np.ones(3)]
    return torch.tensor(
        BSpline(knots, np.eye(controls), 3)(np.linspace(0, 1, count)), dtype=torch.float32
    )


def weights(progress, region):
    """Soft spatial masks. Keep original time order even with pauses or backtracking."""
    if progress.ndim != 2 or region.shape != (len(progress), 2):
        raise ValueError("expected progress[B,T], region[B,2]")
    left, right = region[:, :1], region[:, 1:]
    enter = torch.sigmoid((progress - left) * 75.0)
    leave = torch.sigmoid((progress - right) * 75.0)
    return torch.stack([1 - enter, enter - leave, leave], 1)


def features(q, region):
    """[batch,time,5] -> [batch,phase,7]. Time and lengths scaled per demonstration.

    Amplitude uses sqrt(2)*std. Frequency uses lateral RMS derivative / RMS
    displacement, in cycles per demonstration. It is a proxy for non-sinusoids.
    """
    ds, dy = torch.gradient(q[:, :, :2], dim=1)[0].unbind(-1)
    ds, dy = ds * (q.shape[1] - 1), dy * (q.shape[1] - 1)
    w = weights(q[:, :, 0], region)
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-7)

    def mean(x):
        return (w * x.unsqueeze(1)).sum(-1)

    y = q[:, :, 1]
    var = (mean(y.square()) - mean(y).square()).clamp_min(0.0)
    amp = (2 * var + 1e-12).sqrt()
    freq = (mean(dy.square()) / (var + 1e-6) + 1e-12).sqrt() / (2 * math.pi)
    dwell = torch.sigmoid((0.25 - ds.abs()) * 16)
    return torch.stack([mean(ds), amp, freq, mean(dwell), *(mean(q[:, :, j]) for j in (2, 3, 4))], -1)


def change(feat):
    """Local change relative to each participant's own run-in and run-out."""
    return feat[:, 1] - (feat[:, 0] + feat[:, 2]) * 0.5


def paired_difference(feat):
    if len(feat) % 2:
        raise ValueError("A and B must be in the same batch")
    delta = change(feat)
    return delta[1::2] - delta[::2]


def feature_mask(mask):
    # One unobserved axis cannot receive a pseudo-label from the other axes.
    return mask[..., [0, 1, 1, 0, 2, 3, 4]]


def describe(path, region, mask):
    q = torch.as_tensor(np.asarray(path), dtype=torch.float32)[None]
    f = features(q, torch.tensor([region], dtype=q.dtype))[0]
    available = feature_mask(torch.tensor(mask, dtype=torch.bool))
    return {
        p: {
            name: round(float(v), 6) if valid else None
            for name, v, valid in zip(FEATURES, row, available)
        }
        for p, row in zip(PHASES, f)
    }
