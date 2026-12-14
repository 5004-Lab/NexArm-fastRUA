"""Recompute a separate evidence ledger; preserve all original source splits and tracks."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .tool_grounding import keypoints, locate
from .tool_tracking import point_check, track


def segments(data):
    start = 0
    while start < len(data):
        ref = data[start].get("ref")
        end = start + 1
        while end < len(data) and data[end].get("ref") == ref:
            end += 1
        if ref is not None:
            yield start, end
        start = end


def temporal(data, times):
    rows = []
    for lo, hi in segments(data):
        if hi - lo < 12 or times[hi - 1] - times[lo] < 1:
            continue
        run = data[lo:hi]
        t = np.asarray(times[lo:hi])
        raw = np.array([x["local"] for x in run])
        pos = raw.copy()
        pos[1:-1] = (raw[:-2] + 2 * raw[1:-1] + raw[2:]) / 4
        delta = np.median(pos[-3:], axis=0) - np.median(pos[:3], axis=0)
        net = np.linalg.norm(delta)
        noise = max(1.0, float(np.median([v["gap"] for v in run])) / 2)
        if net < max(5, 3 * noise):
            continue
        axis = delta / net
        u, v = ((pos - pos[0]) @ np.array([[axis[0], axis[1]], [axis[1], -axis[0]]])).T
        # Two-sided smoothing is offline only. Frame centres retain their original PTSs.
        speed = np.gradient(u, t)
        turns = []
        direction = 0
        peak = 0
        for i, x in enumerate(v):
            if direction == 0:
                if abs(x - v[peak]) >= 3 * noise:
                    direction = 1 if x > v[peak] else -1
                    peak = i
            elif direction * (x - v[peak]) >= 0:
                peak = i
            elif direction * (v[peak] - x) >= 3 * noise:
                turns.append(peak)
                peak = i
                direction *= -1
        hz = None
        if len(turns) >= 5:
            hz = float(1 / np.median(t[turns[2:]] - t[turns[:-2]]))
        # Test unsmoothed positions so the first moving point after a pause
        # cannot leak back into its last still frame. Count edges only once.
        stops = np.zeros(len(t), bool)
        edges = np.zeros(len(t) - 1, bool)
        for i in range(len(t)):
            j = np.searchsorted(t, t[i] + 0.25)
            if (
                j < len(t)
                and np.max(np.linalg.norm(raw[i : j + 1] - raw[i], axis=1)) <= 2 * noise
            ):
                stops[i : j + 1] = True
                edges[i:j] = True
        stopped = float(np.diff(t)[edges].sum())
        for i, x in enumerate(run):
            x.update(
                feed=u[i],
                lateral=v[i],
                speed=speed[i],
                turn=i in turns,
                still=bool(stops[i]),
            )
        q = np.percentile(v, [5, 95])
        rows.append(
            {
                "lo": lo,
                "hi": hi - 1,
                "advance": net,
                "amplitude": float((q[1] - q[0]) / 2),
                "rate": hz,
                "turns": len(turns),
                "dwell": stopped,
                "noise": noise,
                "axis": axis,
            }
        )
    return rows


def report(row, images, audit=None):
    rgb = [np.asarray(im) for im in images]
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in rgb]
    k = keypoints(rgb)
    times = np.asarray(row["times"])
    if (
        len(times) != 64
        or len(row["xy"]) != 64
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Expected 64 strictly increasing source timestamps")
    data = track(gray, k, times)
    size = np.array([row["width"], row["height"]])
    for i, d in enumerate(data):
        old = np.asarray(row["xy"][i]) * size
        d.update(old=old, time=row["times"][i])
        if audit is not None and i > 0:
            d["cycle"] = audit["back"][i]
        if d["light"] is not None:
            d["lightGap"] = np.linalg.norm(d["light"] - old)
        if "tip" in d:
            d["distance"] = np.linalg.norm(d["tip"] - old)
            if "check" not in d:
                probe = locate(rgb[i])
                if probe.get("tip"):
                    t = np.array(probe["tip"]) * size / 1000
                    s = np.array(probe["shaft"]) * size / 1000
                    if point_check(gray[i], t, s) == "anchor":
                        d["probe"] = t
                        d["prevErr"] = np.linalg.norm(t - old)
                        d["newErr"] = np.linalg.norm(t - d["tip"])
    runs = temporal(data, row["times"])
    return {
        **{n: row[n] for n in ["code", "split", "video", "width", "height", "sha256"]},
        "frames": data,
        "runs": runs,
    }


def summary(rows):
    data = [f for row in rows for f in row["frames"]]

    def metric(name):
        v = [f[name] for f in data if f.get(name) is not None]
        if not v:
            return None
        return {
            "n": len(v),
            "median": np.median(v),
            "p90": np.percentile(v, 90),
            "max": max(v),
        }

    return {
        "windows": len(rows),
        "sources": len({x["video"] for x in rows}),
        "n": len(data),
        **{
            name: sum(f.get(name) is not None for f in data)
            for name in ["light", "tip", "local", "feed"]
        },
        **{
            k: metric(k)
            for k in [
                "distance",
                "cycle",
                "lightGap",
                "prevErr",
                "raftErr",
                "linearErr",
                "newErr",
                "gap",
                "regError",
            ]
        },
        "over10": sum(f.get("cycle", 0) > 10 for f in data),
    }


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 7)
    if isinstance(x, np.integer):
        return int(x)
    return x


def publish(rows, out):
    out.mkdir(exist_ok=True, parents=True)
    items = []
    for row in rows:
        item = {k: v for k, v in row.items() if k != "frames"}
        items.append({**item, "stats": summary([row])})
    packet = {
        "windows": items,
        "all": summary(rows),
        "validation": summary([x for x in rows if x["split"] == "validation"]),
    }

    def dump(file, doc):
        tmp = file.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                clean(doc), ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ),
            encoding="utf8",
        )
        tmp.replace(file)

    dump(out / "index.json", packet)
    dump(out / "evidence.json", rows)
    cols = [
        "time",
        "state",
        "check",
        "ref",
        "gap",
        "fb",
        "tracks",
        "regError",
        "referenceCount",
        "distance",
        "prevErr",
        "raftErr",
        "linearErr",
        "newErr",
        "cycle",
        "lightGap",
        "feed",
        "lateral",
        "speed",
        "turn",
        "still",
    ]
    pts = [
        "old",
        "light",
        "seed",
        "body",
        "surface",
        "tip",
        "shaft",
        "local",
        "probe",
        "raft",
        "linear",
    ]
    with (out / "evidence.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "code",
                "split",
                "i",
                *cols,
                *[k + "_" + d for k in pts for d in ("x", "y")],
            ]
        )
        for row in rows:
            for i, d in enumerate(clean(row["frames"])):
                w.writerow(
                    [
                        row["code"],
                        row["split"],
                        i,
                        *[d.get(k) for k in cols],
                        *[v for k in pts for v in (d.get(k) or [None, None])],
                    ]
                )
    print(json.dumps(clean(packet["all"])))


def checked_video(rec, row, hashes):
    from ..files import digest

    path = rec.video(row["video"])
    if path not in hashes:
        hashes[path] = digest(path)
    if hashes[path] != row["sha256"]:
        raise ValueError("Source digest mismatch " + row["code"])
    return path


def main(graph, out, audit):
    from ..studio.records import Records
    from .observation_audit import frames

    rec = Records()
    cv2.setNumThreads(1)
    observations = (
        {r["code"]: r for r in json.loads(audit.read_text(encoding="utf8"))["rows"]}
        if audit
        else {}
    )
    rows = []
    hashes = {}
    for r in json.loads(graph.read_text(encoding="utf8"))["rows"]:
        cv2.setRNGSeed(17)
        row = report(
            r, frames(checked_video(rec, r, hashes), r), observations.get(r["code"])
        )
        rows.append(row)
        print(r["code"], summary([row])["tip"], len(row["runs"]), flush=True)
    publish(rows, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("graph", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--audit", type=Path)
    args = p.parse_args()
    main(args.graph, args.out, args.audit)
