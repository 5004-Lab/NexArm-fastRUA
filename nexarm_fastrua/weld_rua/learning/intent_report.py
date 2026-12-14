"""Source-paired evaluation of spatial anticipation and realized event timing."""

import argparse
import csv
import zipfile
from pathlib import Path

import numpy as np

from ..files import digest, read, save
from .context_memory import load, norm
from .context_report import naive, score
from .episode_detail import details
from .intent_memory import labels
from .intent_policy import GROUPS
from .retrieval_policy import SEEDS
from .teaching_report import paired


def adapt(x, h):
    """Causal vector autoregression. Fit on completed transitions at each block boundary."""
    answers = []
    for j in range(32, 64, h):
        v = np.diff(x[:, j - 32 : j], axis=1)
        scale = np.maximum(np.linalg.norm(v, axis=2).mean(1), 1e-5)
        v = v / scale[:, None, None]
        v = v / np.maximum(1, np.linalg.norm(v, axis=-1, keepdims=True) / 3)
        # Use three preceding displacements and a shared xy coefficient per lag.
        design = np.stack([v[:, k : k + 28] for k in range(3)], -1).reshape(
            len(v), -1, 3
        )
        transpose = design.transpose(0, 2, 1)
        weights = np.linalg.solve(
            transpose @ design + np.eye(3) * 18,
            transpose @ v[:, 3:].reshape(len(v), -1, 1),
        )
        recent = v[:, -3:].transpose(0, 2, 1)
        steps = []
        for k in range(h):
            d = recent @ weights
            d = d / np.maximum(1, np.linalg.norm(d, axis=1, keepdims=True) / 2.5)
            recent = np.concatenate([recent[:, :, 1:], d], axis=2)
            steps.append(d[:, :, 0])
        answers.append(np.stack(steps, 1).cumsum(1) * scale[:, None, None])
    pivot = x[:, 31:63:h].repeat(h, axis=1)
    return pivot, np.concatenate(answers, axis=1)


def confusion(a, b):
    return np.bincount((3 * a + b).ravel(), minlength=9).reshape(3, 3)


def rates(c):
    f = 2 * c.diagonal() / np.maximum(1, c.sum(0) + c.sum(1))
    return {
        "turn": float(f[1]),
        "pause": float(f[2]),
        "macro": float(f.mean()),
        "table": c.tolist(),
    }


def analysis(refs):
    x = np.array([r["xy"] for r in refs])
    times = np.array([r["times"] for r in refs])
    wh = np.array([[r["width"], r["height"]] for r in refs], float)
    wh /= norm(wh)[:, None]
    return x, times, wh


def events(data, pred, h):
    """With feedback, count only displacement produced within a block, never resets."""
    x, t, w = data
    plane = x * w[:, None]
    pred = pred * w[:, None]
    dt = np.diff(t[:, :32], axis=1)
    future = np.diff(t[:, 31:], axis=1)
    if h == 32:
        return labels(plane[:, :32], pred, dt, future)
    if h != 4:
        raise ValueError("Unknown horizon")
    limit = np.maximum(
        0.48 * np.median(norm(np.diff(plane[:, :32], axis=1)) / dt, axis=1), 1e-4
    )
    anchor = plane[:, 31:63:4]
    old = anchor - plane[:, 27:59:4]
    new = pred[:, 3::4] - anchor
    seq = np.concatenate([anchor[:, :, None], pred.reshape(-1, 8, 4, 2)], 2)
    quiet = (
        norm(np.diff(seq, axis=2)) / future.reshape(-1, 8, 4) <= limit[:, None, None]
    )
    pause = (quiet[:, :, :-1] & quiet[:, :, 1:]).any(2)
    turn = (
        ((old * new).sum(-1) < 0)
        & (norm(old) > (t[:, 31:63:4] - t[:, 27:59:4]) * limit[:, None])
        & (norm(new) > future.reshape(-1, 8, 4).sum(-1) * limit[:, None])
    )
    return np.where(pause, 2, np.where(turn, 1, 0)), new / np.maximum(
        norm(new)[:, :, None], 1e-10
    )


def classify(states, bias):
    return (np.log(np.maximum(states, 1e-10)) + np.array([0, *bias])).argmax(-1)


def calibrate(x, pred, h, truth, states):
    pivot, drift = adapt(x, h)
    best = np.inf
    for a in np.arange(0, 1.01, 0.125):
        for b in np.arange(0, 1.01, 0.125):
            p = pivot + (pred - pivot) * a + b * drift
            e = norm(p - x[:, 32:])
            span = np.abs(
                norm(p - pivot).reshape(len(x), -1, h).max(2)
                - norm(x[:, 32:] - pivot).reshape(len(x), -1, h).max(2)
            )
            cost = e.mean() + 0.35 * e[:, h - 1 :: h].mean() + 0.23 * span.mean()
            if cost < best:
                best = cost
                scale = [float(a), float(b)]
    options = []
    for u in np.arange(-1.5, 2.01, 0.125):
        for v in np.arange(-1.5, 2.01, 0.125):
            s = rates(confusion(truth, classify(states, (u, v))))["macro"]
            options.append((s, -abs(u) - abs(v), u, v))
    return {"scale": scale, "bias": list(max(options)[2:]), "cost": float(best)}


def baseline(previous, split, train, rows, h, doc):
    seedpaths = {s: np.load(previous / split / f"real-{s}.npz") for s in SEEDS}
    data = {
        k: np.array([naive(r["xy"], h, k == "velocity") for r in rows])
        for k in ("hold", "velocity")
    }
    data["prior"] = np.mean([f[str(h)] for f in seedpaths.values()], axis=0)
    if h == 32:
        if doc["alpha"] != 1:
            raise ValueError("Old drift guide was not seed-invariant")
        data["trend"] = np.array(doc["examples"]["32"]["trend"])
        d = details(list(seedpaths.items()), train, rows, doc["gain"])["detail"]
        full = {s: data["trend"] + (y - seedpaths[s]["32"]) for s, y in d}
        np.testing.assert_allclose(
            full[42], doc["examples"]["32"]["multiscale"], atol=2e-6
        )
        data["multi"] = np.mean(list(full.values()), axis=0)
    for f in seedpaths.values():
        f.close()
    return data


def local_course(x, h):
    # Last fully observed displacements at scales the current boundary.
    out = []
    for j in range(32, 64, h):
        v = x[:, j - 32 : j]
        # Phase candidates in this same prefix, conditioned on four most recent velocity lags.
        step = np.diff(v, axis=1)
        scale = np.maximum(np.mean(norm(step), 1), 1e-5)
        idx = np.arange(3, 27)
        offsets = np.arange(-3, 1)
        z = step[:, idx[:, None] + offsets] / scale[:, None, None, None]
        q = step[:, None, -4:] / scale[:, None, None, None]
        dist = norm(z - q)
        ds = (dist * np.array([0.1, 0.15, 0.25, 0.5])).sum(2)
        w = np.exp(-ds * 2)
        delta = step[:, idx[:, None] + np.arange(1, 5)]
        corr = (delta * w[:, :, None, None]).sum(1) / np.maximum(
            w.sum(1)[:, None, None], 0.001
        )
        out.append(np.pad(corr.cumsum(1), ((0, 0), (0, h - 4), (0, 0)), mode="edge"))
    return np.concatenate(out, axis=1)


def choose_memory(data, p, h, pivot, course):
    """Fit the same clip-memory mixing coefficients for every learned arm."""
    x = data[0]
    options = []
    for a in [0.5, 0.625, 0.75, 0.875, 1]:
        for b in [0, 0.25, 0.5, 0.75, 1, 1.25]:
            trial = pivot + a * (p - pivot) + b * course
            e = norm(trial - x[:, 32:])
            radius = norm(trial - pivot).reshape(len(x), -1, h).max(2)
            ref = norm(x[:, 32:] - pivot).reshape(len(x), -1, h).max(2)
            # Compare predicted movement over each four-point phase.
            origin = (
                pivot[:, ::4]
                if h == 4
                else np.concatenate([pivot[:, :1], trial[:, 3:-1:4]], axis=1)
            )
            leg = norm(trial[:, 3::4] - origin - (x[:, 35::4] - x[:, 31:63:4]))
            loss = (
                e.mean()
                + 0.35 * e[:, h - 1 :: h].mean()
                + 0.12 * abs(radius - ref).mean()
                + 0.18 * leg.mean()
            )
            options.append((float(loss), a, b))
    return list(min(options)[1:])


def realize(data, p, h, phase, unit, gain):
    """Use only the history at each origin. Reparameterize each block in local time."""
    if gain == 0:
        return p.copy()
    x, t, w = data
    xy = x * w[:, None]
    step = np.diff(t[:, :32], axis=1)
    limit = np.maximum(
        0.48 * np.median(norm(np.diff(xy[:, :32], axis=1)) / step, axis=1), 1e-4
    )
    obs = xy[:, 31]
    prev = obs - xy[:, 27]
    result = []

    def normalize(a):
        return a / np.maximum(norm(a)[:, None], 1e-10)

    for j in range(8):
        i = 31 + 4 * j
        if h == 4:
            obs = xy[:, i]
            prev = obs - xy[:, i - 4]
        dt = np.diff(t[:, i : i + 5], axis=1)
        flag = phase[:, j]
        path = p[:, j * 4 : j * 4 + 4] * w[:, None]
        delta = path - obs[:, None]
        direction = normalize(delta[:, -1])
        v = unit[:, j]
        direction = np.where(
            ((flag == 1) | (h == 32))[:, None],
            normalize(direction + 0.4 * v),
            direction,
        )
        old = normalize(prev)
        moving = norm(prev) > limit * (t[:, i] - t[:, i - 4])
        reverse = (flag == 1) & moving
        # Project a reversal into the backwards half-plane. Retain the lateral component.
        align = (old * direction).sum(1)
        back = normalize(direction - (np.maximum(align, 0) + 0.45)[:, None] * old)
        direction = np.where(reverse[:, None], back, direction)
        base = limit * dt.sum(1)
        length = norm(delta[:, -1])
        length = (
            np.maximum(length, base * 1.12)
            if h == 32
            else np.where(reverse, np.maximum(length, base * 1.03), length)
        )
        # Low speed at the central two intervals, continuous progression elsewhere.
        u = dt.cumsum(1) / dt.sum(1)[:, None]
        dwell = flag == 2
        hold_time = np.array([0.45, 0.5, 0.55, 1])
        u = np.where(dwell[:, None], hold_time, u)
        length = np.where(dwell, np.minimum(norm(delta[:, -1]), base * 1.4), length)
        corrected = direction[:, None] * length[:, None, None] * u[:, :, None]
        # For ordinary motion keep the first observed trend and redistribute the remaining time.
        segment = delta[:, -1:] - delta[:, :1]
        regular = delta[:, :1] + segment * np.linspace(0, 1, 4)[None, :, None]
        if h == 4:
            corrected = np.where(
                (~(dwell | reverse))[:, None, None], regular, corrected
            )
        plan = obs[:, None] + (1 - gain) * delta + gain * corrected
        result.append(plan)
        prev = plan[:, -1] - obs
        obs = plan[:, -1]
    return np.concatenate(result, axis=1) / w[:, None]


def choose_gain(data, p, h, phase, unit, truth):
    x = data[0]
    error = lambda a: norm(a - x[:, 32:])
    base = error(p)
    sweep = []
    for gain in np.linspace(0, 1, 51):
        path = realize(data, p, h, phase, unit, gain)
        phase_hat, _ = events(data, path, h)
        scores = rates(confusion(truth, phase_hat))
        err = error(path)
        ade = float(err.mean())
        last = float(err[:, h - 1 :: h].mean())
        permitted = bool(
            ade <= 1.03 * base.mean() and last <= 1.03 * base[:, h - 1 :: h].mean()
        )
        sweep.append(
            {
                "gain": gain,
                "ade": ade,
                "blockEnd": last,
                "permitted": permitted,
                **scores,
            }
        )
    return max(
        (z for z in sweep if z["permitted"]), key=lambda q: (q["macro"], -q["ade"])
    )["gain"], sweep


def evaluate(data, p, h, truth, heading):
    x, _, _ = data
    event, unit = events(data, p, h)
    starts = (
        x[:, 31:63:4] if h == 4 else np.concatenate([x[:, 31:32], p[:, 3:-1:4]], axis=1)
    )
    actual = x[:, 35::4] - x[:, 31:63:4]
    pred = p[:, 3::4] - starts
    origin = x[:, 31:63:h].repeat(h, axis=1)
    block = norm(p - origin).reshape(len(x), -1, h).max(2)
    span = norm(x[:, 32:] - origin).reshape(len(x), -1, h).max(2)
    return event, {
        "cos": (unit * heading).sum(2).mean(1),
        "legError": norm(pred - actual).mean(1),
        "blockEnd": norm(p - x[:, 32:])[:, h - 1 :: h].mean(1),
        "extent": abs(block - span).mean(1),
        "phaseMismatch": (event != truth).mean(1),
        "hit": (norm(p - x[:, 32:]) < norm(x[:, 32:] - origin)).mean(1),
    }


def gather(path, split, arm):
    runs = []
    for s in SEEDS:
        with np.load(path / split / f"{arm}-{s}.npz") as f:
            runs.append({k: f[k].astype(float) for k in ("xy", "states", "direction")})
    return {k: np.stack([r[k] for r in runs]) for k in runs[0]}


def compact(q, dec=8):
    return np.asarray(q).round(dec).tolist()


def summarize(groups, folder, previous, split, h, doc, refs, cal):
    rows = groups[split]
    data = analysis(refs)
    x = data[0]
    truth, heading = events(data, x[:, 32:], 32)
    np.testing.assert_array_equal(events(data, x[:, 32:], 4)[0], truth)
    bank = folder if h == 32 else folder / "feedback"
    model = {k: gather(bank, split, k) for k in GROUPS}
    if split == "validation":
        cal[str(h)] = calibrate(
            x,
            model["intent"]["xy"].mean(0),
            h,
            truth,
            model["intent"]["states"].mean(0),
        )
    spec = cal[str(h)]
    a, b = spec["scale"]
    pivot, drift = adapt(x, h)
    course = local_course(x, h)
    if split == "validation":
        initial = pivot + a * (model["intent"]["xy"].mean(0) - pivot) + b * drift
        spec["local"] = choose_memory(data, initial, h, pivot, course)
    motion, recall = spec["local"]
    paths = {}
    heads = {}
    seed_metrics = {}
    for arm, m in model.items():
        raw = m["xy"]
        ys = pivot + a * (raw - pivot) + b * drift
        initial = ys.mean(0)
        ys = pivot + motion * (ys - pivot) + recall * course
        paths[arm] = ys.mean(0)

        if arm not in ("noTiming", "noIntent"):
            state = m["states"].mean(0)
            phase = classify(state, spec["bias"])
            vec = m["direction"].mean(0)
            unit = vec / np.maximum(norm(vec)[:, :, None], 1e-9)
            heads[arm] = {
                **rates(confusion(truth, phase)),
                "cos": float((unit * heading).sum(2).mean()),
                "pred": phase.tolist(),
            }
            if arm == "intent":
                heads[arm].update(prob=compact(state, 5), heading=compact(unit, 5))
            if arm == "intent":
                paths["unguided"] = paths[arm]
                if split == "validation":
                    gain, sweep = choose_gain(data, paths[arm], h, phase, unit, truth)
                    spec.update(gain=gain, sweep=sweep)
                paths["noLocal"] = realize(data, initial, h, phase, unit, spec["gain"])
            paths[arm] = realize(data, paths[arm], h, phase, unit, spec["gain"])
            for i in range(len(SEEDS)):
                seed_unit = m["direction"][i]
                seed_unit = seed_unit / np.maximum(norm(seed_unit)[:, :, None], 1e-9)
                ys[i] = realize(
                    data,
                    ys[i],
                    h,
                    classify(m["states"][i], spec["bias"]),
                    seed_unit,
                    spec["gain"],
                )
        me = norm(ys - x[None, :, 32:])
        seed_metrics[arm] = {
            "ade": me.mean((1, 2)).tolist(),
            "fde": me[:, :, -1].mean(1).tolist(),
        }
    paths.update(
        local=pivot + course, raw=model["intent"]["xy"].mean(0), ar=pivot + drift
    )
    paths.update(baseline(previous, split, groups["train"], rows, h, doc))
    records = []
    stats = {}
    export = []
    by_window = {}
    for arm, p in paths.items():
        if not np.isfinite(p).all() or p.shape != x[:, 32:].shape:
            raise ValueError("Invalid forecast")
        realized, scores = evaluate(data, p, h, truth, heading)
        each = []
        for i, (r, yp) in enumerate(zip(rows, p, strict=True)):
            s = score(r, yp, h)
            s.update({k: float(v[i]) for k, v in scores.items()})
            each.append({"metrics": s})
            export.append({"code": r["code"], "h": h, "arm": arm, **s})
        stats[arm] = {
            k: float(np.mean([e["metrics"][k] for e in each]))
            for k in each[0]["metrics"]
        }
        stats[arm].update(rates(confusion(truth, realized)))
        by_window[arm] = {
            "xy": compact(p),
            "phase": realized.tolist(),
            "cos": compact(scores["cos"], 5),
        }
        records.append({"arm": "real" if arm == "intent" else arm, "rows": each})
    comparisons = paired(records, refs, tuple(k for k in paths if k != "intent"))
    return {
        "spec": spec,
        "stats": stats,
        "byWindow": by_window,
        "heads": heads,
        "truth": truth.tolist(),
        "seedMetrics": seed_metrics,
        "comparisons": comparisons,
    }, export


def report(live, previous, folder):
    out = folder / "public"
    out.mkdir(exist_ok=True)
    groups, _, _, base = load(live, previous)
    setup = {
        "seeds": list(SEEDS),
        "training": len(groups["train"]),
        "sources": len({r["sha256"] for r in groups["train"]}),
    }
    for path in (folder, folder / "feedback"):
        lock = read(path / "locked.json")
        if lock["base"] != base or {(r["arm"], r["seed"]) for r in lock["runs"]} != {
            (a, s) for a in GROUPS for s in SEEDS
        }:
            raise ValueError("Missing experiment")
        setup["gpu"] = lock["gpu"]
        for row in lock["runs"]:
            if digest(path / "{arm}-{seed}.pt".format(**row)) != row["sha256"]:
                raise ValueError("Bad checkpoint")
    cal = {}
    for split in ["validation", "test", "legacy"]:
        old = read(previous / "metrics" / f"{split}.json")
        refs = [
            {k: v for k, v in r.items() if k not in ("matches", "trend")}
            for r in old["references"]
        ]
        for row, r in zip(groups[split], refs, strict=True):
            if (
                row["sha256"] != r["source"]
                or row["code"] != r["code"]
                or row["xy"] != r["xy"]
                or row["times"] != r["times"]
            ):
                raise ValueError("Changed reference")
        data = {"references": refs, "setup": setup}
        metrics = []
        for h in (32, 4):
            result, records = summarize(
                groups, folder, previous, split, h, old, refs, cal
            )
            data[str(h)] = result
            metrics.extend(records)
            print(
                split,
                h,
                cal[str(h)]["gain"],
                result["stats"]["intent"]["ade"],
                flush=True,
            )
        if split == "validation":
            save(folder / "calibration.json", cal)
        save(out / f"{split}.json", data)
        with (out / f"{split}.csv").open("w", encoding="utf-8", newline="") as file:
            w = csv.DictWriter(file, fieldnames=list(metrics[0]))
            w.writeheader()
            w.writerows(metrics)
    with zipfile.ZipFile(out / "intent.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in folder.rglob("*"):
            if (
                f.is_file()
                and f.suffix in {".npz", ".pt", ".csv", ".json"}
                and f.name != "progress.json"
            ):
                z.write(f, f.relative_to(folder))
        for f in Path(__file__).parent.glob("intent_*.py"):
            z.write(f, "learning/" + f.name)
    print("Published", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("live", "previous", "folder"):
        parser.add_argument(k, type=Path)
    report(**vars(parser.parse_args()))
