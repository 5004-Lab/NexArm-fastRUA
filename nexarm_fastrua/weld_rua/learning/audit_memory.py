"""Restore within-phase variation from observed motion without moving model endpoints."""

import numpy as np

from .context_memory import norm
from .intent_report import confusion, events, rates


def memory(x, wh, h):
    """All source fragments end at or before this forecast's observation cutoff."""
    if h not in (4, 32):
        raise ValueError("Invalid horizon")
    if h == 32 and x.shape[1] < 32 or h == 4 and x.shape[1] < 60:
        raise ValueError("Missing observations")
    seq = np.stack([x[:, j - 32 : j] for j in range(32, 64, h)], 1) * wh[:, None, None]
    steps = np.diff(seq, axis=2)
    scale = np.maximum(norm(steps).mean(2), 1e-6)
    # The key is four steps of context. The value contains its next four steps.
    keys = np.arange(3, 27)
    history = steps[:, :, keys[:, None] + np.arange(-3, 1)]
    future = steps[:, :, keys[:, None] + np.arange(1, 5)].cumsum(3)
    dist = norm(history - steps[:, :, None, -4:]).mean(3)
    residue = (
        future - future[:, :, :, -1:] * np.arange(1, 5)[None, None, None, :, None] / 4
    )
    cap = np.maximum(1, norm(residue).max(3) / (scale[:, :, None] * 2))
    return seq[:, :, -1], dist, future[:, :, :, -1], residue / cap[:, :, :, None, None]


def detail(mem, p, wh, phase):
    """Match context and proposed displacement; do not query the reference future."""
    anchor, cost, end, curve = mem
    n, k = anchor.shape[:2]
    groups = 8 // k
    seg = (p * wh[:, None]).reshape(n, k, groups, 4, 2)
    start = np.concatenate([anchor[:, :, None], seg[:, :, :-1, -1]], axis=2)
    delta = seg[:, :, :, -1] - start
    err = norm(end[:, :, None] - delta[:, :, :, None])
    donor = (cost[:, :, None] + err * 0.5).argmin(3)
    r = curve[np.arange(n)[:, None, None], np.arange(k)[None, :, None], donor]
    if phase is not None:
        r = r * (phase.reshape(n, k, groups) != 2)[:, :, :, None, None]
    return r.reshape(n, 32, 2) / wh[:, None]


def calibrate(data, h, prior, policy, phase, truth):
    # Only validation labels are used. Keep all tested operating points.
    x, _, wh = data
    mem = memory(x, wh, h)
    trials = []
    for beta in np.linspace(0, 1, 9):
        p = (1 - beta) * prior + beta * policy
        residual = detail(mem, p, wh, phase)
        for gain in np.linspace(0, 1, 11):
            y = p + gain * residual
            e = norm(y - x[:, 32:])
            event, _ = events(data, y, h)
            f = rates(confusion(truth, event))
            trials.append(
                {
                    "beta": float(beta),
                    "gain": float(gain),
                    "ade": float(e.mean()),
                    "end": float(e[:, h - 1 :: h].mean()),
                    "macro": f["macro"],
                }
            )
    limit = 1.03 * min(a["ade"] for a in trials)
    endlimit = 1.03 * min(a["end"] for a in trials)
    pool = [v for v in trials if v["ade"] <= limit and v["end"] <= endlimit]
    if not pool:
        raise ValueError("No setting meets both validation targets")
    return max(pool, key=lambda v: (v["macro"], -v["ade"])), trials


def variants(data, h, base, previous, params):
    x, _, wh = data
    bank = memory(x, wh, h)
    result = {}
    for arm, name in [
        ("intent", "adaptive"),
        ("none", "noGraph"),
        ("shuffled", "shuffled"),
    ]:
        policy = np.asarray(previous["byWindow"][arm]["xy"])
        phase = np.asarray(previous["heads"][arm]["pred"])
        beta = params["beta"]
        mix = (1 - beta) * base + beta * policy
        result[name] = mix + params["gain"] * detail(bank, mix, wh, phase)
        if arm == "intent":
            result["smooth"] = mix
            result["noPhase"] = mix + params["gain"] * detail(bank, mix, wh, None)
            result["noPrior"] = policy + params["gain"] * detail(
                bank, policy, wh, phase
            )
            result["intent"] = policy
    return result
