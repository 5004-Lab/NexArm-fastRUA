"""Train-only context memory and annotations for one-shot intent forecasting."""

import numpy as np
import torch

from .context_memory import norm, observe

CUTS = np.arange(21, 33)
K = 24


def labels(history, future, dt, next_dt):
    """Eight four-step segments, with event labels in the diagonal-normalized plane."""
    last = history[:, -1:]
    d = np.diff(history, axis=1)
    v = norm(d) / dt
    limit = np.maximum(0.48 * np.median(v, axis=1), 1e-4)
    path = np.concatenate([last, future], axis=1)
    speed = norm(np.diff(path, axis=1)) / next_dt
    slow = (speed <= limit[:, None]).reshape(-1, 8, 4)
    stop = (slow[:, :, 1:] & slow[:, :, :-1]).any(-1)
    displacement = np.diff(
        np.concatenate([history[:, [-5]], path[:, ::4]], axis=1), axis=1
    )
    unit = displacement / np.maximum(norm(displacement)[:, :, None], 1e-10)
    past = unit[:, :-1]
    heading = unit[:, 1:]
    turn = (past * heading).sum(-1) < 0
    # A reversal requires a resolved direction on both sides of the boundary.
    travel_time = np.concatenate(
        [dt[:, -4:].sum(1, keepdims=True), next_dt.reshape(-1, 8, 4).sum(2)], 1
    )
    active = norm(displacement) > limit[:, None] * travel_time
    turn &= active[:, 1:] & active[:, :-1]
    return np.where(stop, 2, np.where(turn, 1, 0)), heading


def pack(rows, cuts, visual, hmm, device, *, supervise):
    """All features stop at cut-1. Labels never enter the query tensors."""
    ids = np.repeat(np.arange(len(rows)), len(cuts))
    c = np.tile(cuts, len(rows))
    if min(c) < 21 or max(c) > 32:
        raise ValueError("Invalid prefix")
    xy = np.array([r["xy"] for r in rows])
    t = np.array([r["times"] for r in rows])
    wh = np.array([[r["width"], r["height"]] for r in rows], float)[ids]
    wh /= norm(wh)[:, None]
    take = ids[:, None], c[:, None] + np.arange(-16, 0)
    recent, states, _, _ = observe(xy[take], t[take], wh, hmm)
    # Uniform phase indices for shape descriptors, and physical times for speed.
    j = np.round((c - 1)[:, None] * np.linspace(0, 1, 32)).astype(int)
    raw = xy[ids[:, None], j]
    last = raw[:, -1:]
    p = (raw - last) * wh[:, None]
    slope = (np.linspace(-1, 1, 32)[None, :, None] * p).mean(1)
    axis = slope / np.maximum(norm(slope)[:, None], 1e-10)
    axis[norm(slope) < 1e-10] = [1.0, 0.0]
    rot = np.stack([axis, axis[:, ::-1] * [-1, 1]], 2)
    radius = np.maximum(norm(p).mean(1), 0.0005)
    local = p @ rot / radius[:, None, None]
    steps = np.diff(local, axis=1)
    # Signed direction of the most recent segment is explicit even near a reversal.
    init = (xy[ids, c - 1] - xy[ids, c - 5]) * wh
    init = (init[:, None, :] @ rot)[:, 0]
    init /= np.maximum(norm(init)[:, None], 1e-9)
    dt = np.diff(t[take], axis=1)
    length = norm(steps)
    rate = np.column_stack(
        [
            np.log(radius),
            np.log(dt.mean(1)),
            np.log(0.01 + length.mean(1)),
            np.log(0.01 + length[:, -6:].mean(1)),
        ]
    )
    geom = np.column_stack(
        [
            local[:, ::4].reshape(len(c), -1),
            local[:, -3],
            init,
            rate,
            np.ptp(local[:, :, 0], axis=1),
            np.ptp(local[:, :, 1], axis=1),
            norm(p[:, 0]) / np.maximum(norm(np.diff(p, axis=1)).sum(1), 1e-7),
            length.std(1),
            recent[:, -3:],
        ]
    )
    location = np.column_stack([last[:, 0], axis, wh, (last[:, 0] - 0.5) * axis])
    values = {
        "geom": geom,
        "loc": location,
        "local": local.reshape(len(c), -1),
        "state": states,
        "rate": rate,
        "scale": radius,
        "wh": wh,
        "rot": rot,
        "start": last,
        "init": init,
    }
    if supervise:
        nxt = ids[:, None], c[:, None] + np.arange(32)
        delta = (xy[nxt] - last) * wh[:, None]
        future = delta @ rot
        event = []
        direction = []
        for cut in cuts:
            mask = c == cut
            past = (xy[ids[mask], :cut] - last[mask]) * wh[mask, None] @ rot[mask]
            ev, hd = labels(
                past,
                future[mask],
                np.diff(t[ids[mask], :cut], axis=1),
                np.diff(t[ids[mask], cut - 1 : cut + 32], axis=1),
            )
            event.append(ev)
            direction.append(hd)
        values.update(
            y=future / radius[:, None, None],
            event=np.stack(event, axis=1).reshape(-1, 8),
            direction=np.stack(direction, axis=1).reshape(-1, 8, 2),
        )
    out = {
        k: torch.as_tensor(v, dtype=torch.float32, device=device)
        for k, v in values.items()
    }
    out["visual"] = torch.stack([visual[r["code"]] for r in rows]).to(device)
    out["ids"] = torch.as_tensor(ids, device=device)
    out["sources"] = np.array([r["sha256"] for r in rows])[ids]
    return out


def attach(bank, q, basis):
    """Choose at most one phase per donor window and exclude the query original."""

    def z(k):
        x = bank[k]
        return ((q[k] - x.mean(0)) / x.std(0).clamp_min(0.05)).clamp(-4, 4)

    q["x"] = torch.cat(
        [z("geom"), z("loc"), q["state"], (q["visual"] @ basis)[q["ids"]].clamp(-3, 3)],
        1,
    )
    q["scale_feat"] = z("rate")
    view = 1 - q["visual"] @ bank["visual"].T
    ids = []
    elements = []
    numbers = {v: i for i, v in enumerate(sorted(set(bank["sources"])))}

    def codes(r):
        return torch.as_tensor(
            [numbers.get(v, -1) for v in r["sources"]], device=view.device
        )

    qa, ba = codes(q), codes(bank)
    for i in range(0, len(qa), 192):
        sl = slice(i, i + 192)

        def dist(k, sl=sl):
            return torch.cdist(q[k][sl], bank[k]).square()

        parts = [
            dist("local") / 32,
            0.2 * dist("state"),
            0.12 * dist("scale_feat"),
            0.55 * view[q["ids"][sl]][:, bank["ids"]],
        ]
        cost = sum(parts).masked_fill(qa[sl, None] == ba[None, :], torch.inf)
        vals, phases = cost.reshape(len(cost), -1, len(CUTS)).min(2)
        win = vals.topk(K, largest=False).indices
        key = win * len(CUTS) + phases.gather(1, win)
        elements.append(torch.stack([v.gather(1, key) for v in [cost, *parts]], 2))
        ids.append(key)
    q["key"] = torch.cat(ids)
    q["match"] = torch.cat(elements)
    if not torch.isfinite(q["match"]).all():
        raise ValueError("Insufficient non-self donors")
    return q
