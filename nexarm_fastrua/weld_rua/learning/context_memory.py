"""Past-only visual and motion queries over source-disjoint demonstration transitions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..experience.kinematics import decompose
from ..files import digest, read, save
from .retrieval_cache import PROMPT
from .teaching_study import verify

# At a cut c the last measurement is c-1. The observation frame was decoded at point 15.
CUTS = np.arange(17, 33)
EVAL = np.arange(17, 64)
NEIGHBORS = 24


def available(points, times, wh):
    # Irregular real timestamps. Never use an interpolation endpoint in the future.
    idx = np.searchsorted(points[:, 0], times, side="right") - 1
    if (idx < 0).any() or np.min(np.diff(points[:, 0])) <= 0:
        raise ValueError("Unordered or incomplete track")
    stabilize = points[: idx[16] + 1, 5].mean() >= 0.7
    offset = 3 if stabilize else 1
    return points[idx, offset : offset + 2] / np.array(wh), idx, stabilize


def partitions(live):
    t = live / "audits/teaching-state-01"
    a = live / "agent-runs/WLD-AGENT-1797177770"
    graphs = [t / "corpus/graph.json", a / "graph.json"]
    rows, legacy = (read(f)["rows"] for f in graphs)
    verify(rows)
    for row in rows:
        path = t / "tracks" / (row["sha256"] + ".json")
        rec = read(path)
        pts = np.array(rec["points"])
        pts = pts[(pts[:, 0] >= row["start"]) & (pts[:, 0] <= row["end"])]
        if len(pts) != row["observations"] or rec["sha256"] != row["sha256"]:
            raise ValueError("Track changed")
        track, sample, stable = available(pts, row["times"], rec["size"])
        row.update(
            xy=track.tolist(),
            actual=pts[sample, 0].tolist(),
            stabilized=bool(stable),
            trackHash=digest(path),
        )
    legacy = [v for v in legacy if v["split"] == "validation"]
    omit = {v["sha256"] for v in legacy}
    groups = {
        k: [v for v in rows if v["split"] == k and v["sha256"] not in omit]
        for k in ["train", "validation", "test"]
    }
    groups["legacy"] = legacy
    for v in rows:
        if v["frame_time"] > v["times"][16]:
            raise ValueError("Visual frame beyond first query")
    for group in groups.values():
        for row in group:
            if (
                len(row["xy"]) != 64
                or len(row["times"]) != 64
                or np.min(np.diff(row["times"])) <= 0
            ):
                raise ValueError("Invalid window " + row["code"])
            if not np.isfinite(row["xy"]).all() or not np.isfinite(row["times"]).all():
                raise ValueError("Nonfinite observations")
    return groups, graphs, [t / "frozen.pt", live / "audits/retrieval-v2/frozen.pt"]


def build(live, folder):
    groups, graphs, caches = partitions(live)
    train = groups["train"]
    hmm = decompose(train)
    save(
        folder / "memory.json",
        {
            "graphs": [digest(f) for f in graphs],
            "features": [digest(f) for f in caches],
            "hmm": hmm,
            "tracks": {
                r["code"]: r["trackHash"]
                for group in groups.values()
                for r in group
                if "trackHash" in r
            },
            "partitions": {
                k: [(r["code"], r["sha256"]) for r in v] for k, v in groups.items()
            },
        },
    )


def load(live, folder):
    groups, graphs, caches = partitions(live)
    bank = read(folder / "memory.json")
    if (
        bank["graphs"] != [digest(f) for f in graphs]
        or bank["features"] != [digest(f) for f in caches]
        or bank["tracks"]
        != {
            r["code"]: r["trackHash"]
            for group in groups.values()
            for r in group
            if "trackHash" in r
        }
        or bank["hmm"]["training"] != [r["code"] for r in groups["train"]]
    ):
        raise ValueError("Memory version mismatch")
    feats = {}
    base = None
    for f, graph in zip(caches, graphs, strict=True):
        c = torch.load(f, map_location="cpu", weights_only=True)
        if (
            c["graph"] != digest(graph)
            or c["prompt"] != PROMPT
            or (base and base != c["base"])
        ):
            raise ValueError("Incompatible visual context")
        base = c["base"]
        # Same frozen Fast-RUA block and task prompt, no full-window annotations.
        v = c["hidden"].float().mean(1)
        feats.update(zip(c["codes"], v, strict=True))
    center = torch.stack([feats[r["code"]] for r in groups["train"]]).mean(0)
    return (
        groups,
        bank["hmm"],
        {k: F.normalize(v - center, dim=0) for k, v in feats.items()},
        base,
    )


def norm(v):
    return np.linalg.norm(v, axis=-1)


def observe(xy, times, wh, hmm):
    """B x 16 raw image-plane observations. No query labels or suffix-dependent PCA."""
    delta = np.diff(xy, axis=1) * wh[:, None, :]
    dt = np.diff(times, axis=1)
    if xy.shape[1:] != (16, 2) or np.min(dt) <= 0:
        raise ValueError("A query needs 16 ordered observations")
    dist = norm(delta)
    unit = delta / np.maximum(dist[:, :, None], 1e-12)
    speed = dist / dt
    a, b = unit[:, :-1], unit[:, 1:]
    turn = np.abs(
        np.arctan2(a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0], (a * b).sum(2))
    )
    z = np.concatenate(
        [np.log1p(speed)[:, :, None], unit, np.pad(turn, ((0, 0), (1, 0)))[:, :, None]],
        axis=2,
    )
    z = (z - hmm["center"]) / hmm["scale"]
    pi, trans, mu, var = map(np.asarray, hmm["parameters"])
    emission = -0.5 * (np.log(var) + np.square(z[:, :, None, :] - mu) / var).sum(-1)
    evidence = np.exp(emission - emission.max(-1, keepdims=True))
    prob = []
    for e in evidence.transpose(1, 0, 2):
        u = e * (pi if not prob else prob[-1] @ trans)
        prob.append(u / u.sum(1, keepdims=True))
    prob = np.stack(prob, 1)
    # Orient the local plane by current velocity. Use net displacement at a stop.
    axis = np.where((dist[:, -1] > 1e-9)[:, None], unit[:, -1], delta.sum(1))
    axis = np.where((norm(axis) > 1e-9)[:, None], axis, [1.0, 0.0])
    axis /= norm(axis)[:, None]
    rot = np.stack([axis, axis[:, ::-1] * [-1, 1]], axis=2)
    # Robust local motion scale in fractions of the frame diagonal per step.
    scale = np.maximum(0.5 * dist.mean(1) + 0.5 * dist[:, -4:].mean(1), 1e-4)
    d = (delta @ rot) / scale[:, None, None]
    motion = np.column_stack(
        [
            d[:, -5:].clip(-3, 3).reshape(len(d), -1),
            *[d[:, -k:].mean(1) for k in (3, 7, 15)],
            np.log(np.maximum(speed.mean(1), 1e-5)),
            np.log(dt.mean(1)),
            np.log(scale),
            turn[:, -3:].mean(1),
            turn.mean(1),
            np.mean(speed < 0.48 * np.median(speed, 1)[:, None], 1),
        ]
    )
    state = np.hstack(
        [prob[:, -1], prob[:, -4:].mean(1), prob.mean(1), prob[:, -1] @ trans]
    )
    return motion, np.sqrt(state), rot, scale


def encode(rows, cuts, visual, hmm, device, targets=False):
    """Each rolling query sees its own history only. Labels built separately for fitting."""
    ids = np.repeat(np.arange(len(rows)), len(cuts))
    c = np.tile(cuts, len(rows))
    xy = np.array([r["xy"] for r in rows])
    times = np.array([r["times"] for r in rows])
    wh = np.array([[r["width"], r["height"]] for r in rows], float)[ids]
    wh /= norm(wh)[:, None]
    seq = ids[:, None], c[:, None] + np.arange(-16, 0)
    motion, state, rot, scale = observe(xy[seq], times[seq], wh, hmm)
    start = xy[ids, c - 1]
    values = {
        "motion": motion,
        "state": state,
        "rot": rot,
        "scale": scale,
        "wh": wh,
        "start": start,
    }
    if targets:
        target = xy[ids[:, None], c[:, None] + np.arange(32)]
        values["y"] = (
            ((target - start[:, None, :]) * wh[:, None, :]) @ rot / scale[:, None, None]
        )
    out = {
        k: torch.as_tensor(v, dtype=torch.float32, device=device)
        for k, v in values.items()
    }
    out["visual"] = torch.stack([visual[r["code"]] for r in rows]).to(device)
    out["ids"] = torch.as_tensor(ids, device=device)
    out["sources"] = np.array([r["sha256"] for r in rows])[ids]
    return out


def neighbors(bank, query, device, *, motion_only=False):
    # One best matching phase per other window. Keep a small set for learned selection.
    m = bank["motion"]
    sd = m.std(0).clamp_min(0.08)
    normalize = lambda x: ((x - m.mean(0)) / sd).clamp(-4, 4)
    km = normalize(m)
    query["x"] = normalize(query["motion"])
    sim = query["visual"] @ bank["visual"].T
    key = bank["state"]
    ids, stats = [], []
    source_ids = {k: i for i, k in enumerate(sorted(set(bank["sources"])))}
    sources = torch.as_tensor([source_ids[s] for s in bank["sources"]], device=device)
    qsource = torch.as_tensor(
        [source_ids.get(s, -1) for s in query["sources"]], device=device
    )
    for sl in range(0, len(query["x"]), 256):
        j = slice(sl, sl + 256)
        d = torch.cdist(query["x"][j], km).square() / km.shape[1]
        h = torch.cdist(query["state"][j], key).square() / 4
        v = 1 - sim[query["ids"][j]][:, bank["ids"]]
        if motion_only:
            h = torch.zeros_like(h)
            v = torch.zeros_like(v)
        dist = (d + 0.7 * h + 0.55 * v).masked_fill(
            qsource[j, None] == sources[None, :], torch.inf
        )
        best, phase = dist.reshape(len(d), -1, len(CUTS)).min(-1)
        top = best.topk(NEIGHBORS, largest=False).indices
        idx = top * len(CUTS) + phase.gather(1, top)
        ids.append(idx)
        stats.append(torch.stack([a.gather(1, idx) for a in (dist, d, h, v)], -1))
    if motion_only:
        query["local_match"] = torch.cat(ids)
        query["local_scores"] = torch.cat(stats)
        if not torch.isfinite(query["local_scores"]).all():
            raise ValueError("Insufficient local neighbors")
        return query
    query["match"] = torch.cat(ids)
    query["scores"] = torch.cat(stats)
    if not torch.isfinite(query["scores"]).all():
        raise ValueError("Insufficient distinct donor windows")
    return query


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("live", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    build(args.live, args.folder)
