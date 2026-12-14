"""Long-horizon progress from visually and kinematically similar training episodes."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from ..files import save
from .context_memory import norm, observe
from .retrieval_policy import SEEDS


def describe(rows, visual, hmm):
    wh = np.array([[r["width"], r["height"]] for r in rows], float)
    wh /= norm(wh)[:, None]
    xy = np.asarray([r["xy"][:32] for r in rows])
    ts = np.asarray([r["times"][:32] for r in rows])
    p = (xy - xy[:, 31:]) * wh[:, None, :]
    # Fit global heading over the complete prefix. A single reversal cannot flip it.
    slope = (np.linspace(-1, 1, 32)[None, :, None] * p).mean(1)
    axis = slope / np.maximum(norm(slope)[:, None], 1e-10)
    axis[norm(slope) < 1e-10] = [1.0, 0.0]
    rot = np.stack([axis, axis[:, ::-1] * [-1, 1]], 2)
    scale = np.maximum(norm(p).mean(1), 1e-4)
    local = p @ rot / scale[:, None, None]
    state = observe(xy[:, 16:], ts[:, 16:], wh, hmm)[1]
    speed = norm(np.diff(local, axis=1))
    features = np.column_stack(
        [
            np.log(scale),
            np.log(ts[:, -1] - ts[:, 0]),
            np.log(0.01 + speed.mean(1)),
            np.log(0.01 + speed[:, -6:].mean(1)),
        ]
    )
    images = np.stack([visual[r["code"]].numpy() for r in rows])
    return (
        xy[:, -1:],
        wh,
        rot,
        scale,
        local.reshape(len(rows), -1),
        state,
        features,
        images,
    )


def progress(train, rows, visual, hmm):
    if {r["sha256"] for r in train} & {r["sha256"] for r in rows}:
        raise ValueError("Overlapping long-range memory")
    a, b, u, s, x, t, f, v = describe(train, visual, hmm)
    start, wh, rot, scale, p, z, feat, img = describe(rows, visual, hmm)
    sd = f.std(0).clip(0.08)
    cost = (
        cdist(p, x, "sqeuclidean") / 32
        + 0.2 * cdist(z, t, "sqeuclidean")
        + 0.12 * cdist(feat / sd, f / sd, "sqeuclidean")
        + 0.55 * (1 - img @ v.T)
    )
    ids = np.argsort(cost, axis=1)[:, :24]
    d = np.take_along_axis(cost, ids, axis=1)
    w = np.exp(-(d - d[:, :1]) / 0.4)
    w /= w.sum(1, keepdims=True)
    target = np.asarray([r["xy"][32:] for r in train])
    donor = ((target - a) * b[:, None, :]) @ u / s[:, None, None]
    paths = gaussian_filter1d(donor, sigma=2, axis=1, mode="nearest")
    paths /= np.maximum(1, norm(paths).max(1) / 2.5)[:, None, None]

    def predict(k):
        mass = (w[:, :, None, None] * paths[k]).sum(1)
        return (
            start
            + (mass @ rot.transpose(0, 2, 1)) * scale[:, None, None] / wh[:, None, :]
        )

    aligned = predict(ids)
    return (
        aligned,
        [
            predict(
                (ids + np.random.default_rng(seed).integers(1, len(train))) % len(train)
            )
            for seed in SEEDS
        ],
        [(train[i]["code"], float(v)) for i, v in zip(ids[:, 0], w[:, 0], strict=True)],
    )


def calibrate_trend(folder, train, rows, visual, hmm, out):
    tgt = np.array([r["xy"][32:] for r in rows])
    origin = np.array([r["xy"][31] for r in rows])[:, None, :]
    proposals = progress(train, rows, visual, hmm)[0]
    base = np.stack(
        [np.load(folder / "validation" / f"real-{seed}.npz")["32"] for seed in SEEDS]
    )
    grid = []
    for alpha in np.arange(0, 1.01, 0.125):
        pred = base + alpha * (proposals - base)
        err = norm(pred - tgt)
        extent = np.abs(norm(pred - origin).max(-1) - norm(tgt - origin).max(-1))
        grid.append(
            {
                "alpha": float(alpha),
                "ade": float(err.mean()),
                "last": float(err[:, :, -1].mean()),
                "radius": float(extent.mean()),
            }
        )
    best = min(
        [d for d in grid if d["ade"] <= grid[0]["ade"] * 1.05],
        key=lambda d: d["ade"] + 0.35 * d["last"] + 0.5 * d["radius"],
    )
    save(out / "trend.json", {"grid": grid, "selected": best})
    return best["alpha"]
