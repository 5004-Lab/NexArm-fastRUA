"""Fit a small equivariant correction head on frozen operation tracks.

Only the training partition enters the fit. Branch selection leaves out one
source at a time, conditional on the existing training graph. There is no
access to a query's future path or semantic annotation during prediction.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

SCALES = (2, 4, 8, 16, 32)
RIDGE = (0.01, 0.1, 1.0, 10.0)
GRAPH = (0.0, 0.3, 1.0, 3.0)


def _points(x, n):
    x = np.asarray(x, dtype=float)
    if x.shape != (n, 2) or not np.isfinite(x).all():
        raise ValueError(f"Expected {n} finite image coordinates")
    return x


def _features(x):
    # Scalar coefficients shared across axes prevent a constant screen bias.
    return np.stack([x[-k:].mean(0) - x[-1] for k in SCALES], axis=1)


def _affinity(edges, codes):
    """Cross-demonstration links from shared typed neighbours and state flows."""
    semantic = defaultdict(set)
    flows = defaultdict(lambda: np.zeros(16))
    for edge in edges:
        if edge["split"] != "train":
            raise ValueError("Only the training prior may supply links")
        k, rel = edge["code"], edge["relation"]
        if rel == "时序演化":
            flows[k][4 * edge["i"] + edge["j"]] += float(edge["mass"])
        elif rel in {
            "处于",
            "体现",
            "意图假设",
            "复核",
            "手法归属",
            "节律特征",
            "涉及",
        }:
            semantic[k].add((rel, edge["target"]))
    if set(semantic) != set(codes):
        raise ValueError("Graph codes do not match training windows")
    adj = np.zeros((len(codes), len(codes)))
    for i, a in enumerate(codes):
        for j, b in enumerate(codes[:i]):
            overlap = len(semantic[a] & semantic[b]) / len(semantic[a] | semantic[b])
            ta, tb = flows[a], flows[b]
            total = ta.sum() * tb.sum()
            # Bhattacharyya affinity of the two transition distributions.
            if total > 0:
                overlap *= np.sqrt(ta * tb).sum() / np.sqrt(total)
            adj[i, j] = adj[j, i] = overlap
    return adj


def _single(samples, sources, adj, ridge, strength):
    x = np.stack([_features(v[:32]) for v in samples])
    y = samples[:, 32:] - samples[:, 31:32]
    # Orient each demonstration by its most pronounced prefix displacement.
    v = x[np.arange(len(x)), :, np.argmax(np.linalg.norm(x, axis=1), axis=1)]
    magnitude = np.linalg.norm(v, axis=1)
    floor = max(float(np.median(magnitude)) * 0.25, 1e-6)
    a, b = (v / np.maximum(magnitude[:, None], 1e-12)).T
    a[magnitude == 0] = 1.0
    rotate = np.stack([a, b, -b, a], axis=1).reshape(-1, 2, 2)
    rotate /= np.maximum(magnitude, floor)[:, None, None]
    x, y = rotate @ x, rotate @ y.transpose(0, 2, 1)
    count = Counter(sources)
    weight = np.array([1 / count[s] for s in sources])
    weight /= weight.sum()
    links = adj * (sources[:, None] != sources[None, :]) * np.outer(weight, weight)
    lap = (np.diag(links.sum(1)) - links) / max(links.sum(), 1e-12)
    # Weighted ridge regression with a graph penalty on aligned forecast
    # errors. Smooth the coefficients along time to avoid framewise jitter.
    gram = np.einsum("ick,ij,jcl->kl", x, np.diag(weight) + strength * lap, x)
    rhs = np.einsum("ick,ij,jct->kt", x, np.diag(weight) + strength * lap, y)
    coef = np.linalg.solve(gram + ridge * np.eye(len(SCALES)), rhs)
    d2 = np.diff(np.eye(32), n=2, axis=0)
    return np.linalg.solve(np.eye(32) + 4 * d2.T @ d2, coef.T)


def _rolling(samples, sources, adj, ridge, strength):
    # 17 cuts, each with 16 history points and 32 targets, grouped by origin.
    points = np.stack([samples[:, i - 16 : i + 32] for i in range(16, 33)], axis=1)
    x = np.stack(
        [points[:, :, 16 - k : 16].mean(2) - points[:, :, 15] for k in SCALES[:-1]], -1
    )
    y = (points[:, :, 16:] - points[:, :, 15:16]).transpose(0, 1, 3, 2)
    size = Counter(sources)
    weights = np.array([1 / size[s] for s in sources])
    weights /= weights.sum()
    links = adj * (sources[:, None] != sources[None, :]) * np.outer(weights, weights)
    lap = (np.diag(links.sum(1)) - links) / max(links.sum(), 1e-12)
    # Align each cut in its own local frame, then average inside each clip.
    orient = x[..., -1]
    unit = orient / np.maximum(np.linalg.norm(orient, axis=2, keepdims=True), 1e-12)
    a, b = unit[..., 0], unit[..., 1]
    rot = np.stack([a, b, -b, a], axis=-1).reshape(*a.shape, 2, 2)
    xm, ym = (rot @ x).mean(1), (rot @ y).mean(1)
    gx = np.einsum("ick,ij,jcl->kl", xm, lap, xm)
    gy = np.einsum("ick,ij,jct->kt", xm, lap, ym)
    robust = np.ones(a.shape)
    for _ in range(5):
        w = weights[:, None] * robust / (weights @ robust.sum(1))
        gram = np.einsum("ijck,ij,ijcl->kl", x, w, x)
        rhs = np.einsum("ijck,ij,ijct->kt", x, w, y)
        penalty = ridge * max(gram.trace() / gram.shape[0], 1e-12)
        coef = np.linalg.solve(
            gram + strength * gx + penalty * np.eye(len(gram)), rhs + strength * gy
        )
        resid = np.linalg.norm(x @ coef - y, axis=2).mean(2)
        robust = 1 / np.maximum(resid, max(np.median(resid) / 4, 1e-9))
    d2 = np.diff(np.eye(32), n=2, axis=0)
    return np.pad(np.linalg.solve(np.eye(32) + 4 * d2.T @ d2, coef.T), ((0, 0), (0, 1)))


def fit(rows, edges):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Training windows required")
    codes = [r["code"] for r in rows]
    sources = np.array([r["sha256"] for r in rows])
    if len(set(codes)) != len(rows) or not all(sources) or len(set(sources)) < 3:
        raise ValueError("Need unique samples and at least three training sources")
    samples = np.stack([_points(r["xy"], 64) for r in rows])
    adj = _affinity(edges, codes)
    grid = []
    from itertools import product

    algorithms = {"single": _single, "rolling": _rolling}
    for method, solve_fold in algorithms.items():
        for strength, ridge in product(GRAPH, RIDGE):
            scores = []
            for origin in sorted(set(sources)):
                mask = sources != origin
                coef = solve_fold(
                    samples[mask],
                    sources[mask],
                    adj[np.ix_(mask, mask)],
                    ridge,
                    strength,
                )
                errors = []
                for v in samples[~mask]:
                    delta = coef @ _features(v[:32]).T
                    errors.append(np.linalg.norm(v[31] + delta - v[32:], axis=1))
                e = np.stack(errors)
                scores.append(float(0.8 * e.mean() + 0.2 * e[:, -1].mean()))
            grid.append(
                {
                    "method": method,
                    "ridge": ridge,
                    "graph": strength,
                    "folds": scores,
                    "score": float(np.mean(scores)),
                }
            )

    def solve(item, matrix):
        coef = algorithms[item["method"]](
            samples, sources, matrix, item["ridge"], item["graph"]
        )
        return dict(**item, weights=coef.tolist())

    best = min(grid, key=lambda t: t["score"])
    plain = min((v for v in grid if not v["graph"]), key=lambda t: t["score"])
    linked = min((v for v in grid if v["graph"]), key=lambda t: t["score"])
    single = min((v for v in grid if v["method"] == "single"), key=lambda t: t["score"])
    return {
        "scales": SCALES,
        "train": len(rows),
        "sources": len(set(sources)),
        "grid": grid,
        "single": solve(single, adj),
        "selected": solve(best, adj),
        "plain": solve(plain, adj),
        "linked": solve(linked, adj),
    }


def predict(model, prefix, raw=None):
    x = _points(prefix, 32)
    motion = np.asarray(model["weights"]) @ _features(x).T
    if raw is None:
        return x[-1] + motion, 0.0
    # Use the frozen network only in proportion to agreement. The limit 1/2
    # follows from 2 <a,b> <= ||a||^2 + ||b||^2, with no tuned cut-off.
    candidate = _points(raw, 32) - x[-1]
    energy = float((motion**2 + candidate**2).sum())
    gate = max(0.0, float((motion * candidate).sum()) / energy) if energy else 0.0
    return x[-1] + (1 - gate) * motion + gate * candidate, gate
