"""Automatic teaching-window QC, per-source grouping and training-only experience graph."""

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from ..files import digest, inside, read, save
from ..studio.technique import LABELS, context, decide, geometry, text_cues
from .kinematics import augment, decompose, profile


def resample(q, xy):
    # Never smooth or interpolate across the forecast boundary.
    parts = []
    noise = []
    mid = (q[0, 0] + q[-1, 0]) / 2
    for mask in (q[:, 0] <= mid, q[:, 0] > mid):
        t = q[mask, 0]
        pts = xy[mask]
        if len(t) < 19:
            return None
        grid = np.linspace(t[0], t[-1], 32)
        med = median_filter(pts, (3, 1), mode="nearest")
        sm = gaussian_filter1d(
            med, max(0.68, 0.078 / np.median(np.diff(t))), axis=0, mode="nearest"
        )
        noise.extend(np.linalg.norm(pts - sm, axis=1))
        parts.append(np.column_stack([grid, *[np.interp(grid, t, v) for v in sm.T]]))
    z = np.vstack(parts)
    return z[:, 0], z[:, 1:], float(np.median(noise))


def candidate(q, size, cues, views):
    t0, t1 = q[0, 0], q[-1, 0]
    support = float(q[:, 5].mean())
    raw = q[:, 3:5] if support >= 0.7 else q[:, 1:3]
    coverage = (len(q) - 1) * np.median(np.diff(q[:, 0])) / (t1 - t0)
    if coverage < 0.78 or t1 - t0 < 3.6:
        return "coverage"
    record = resample(q, raw)
    if record is None:
        return "coverage"
    t, xy, noise = record
    extent = float(np.linalg.norm(np.ptp(xy, axis=0)))
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    if (
        extent < max(10, noise * 9)
        or steps.max() > max(0.28 * extent, 5.5)
        or steps.max() > 0.17 * steps.sum()
    ):
        return "noise"
    if np.linalg.norm(np.ptp(xy[:32], axis=0)) < max(4, 4 * noise):
        return "prefix"
    if np.any(xy < 0) or np.any(xy >= size):
        return "drift"
    sig = profile(t, xy, noise)
    if not sig:
        return "direction"
    _, _, _, shape = geometry(t, xy, noise)
    cue = context(cues, t0, t1)
    kind, _ = decide(shape, cue)
    if cue and cue["label"] in ("ambiguous", "other"):
        return "conflict"
    if kind == "unknown" and cue and shape["shape"] != "unknown":
        return "conflict"
    if kind == "unknown":
        if sig["regular"]:
            mode = "周期摆动"
        elif sig["rhythm"] == "连续推进":
            mode = "直线形"
        elif sig["dwell"] >= 0.22:
            mode = "间歇调整"
        else:
            return "unclear"
    else:
        mode = LABELS[kind]
    view = max(views, key=lambda x: min(x["end"], t1) - max(x["start"], t0))
    if view.get("activity") != "操作":
        return "no_operation"
    if re.search(
        "无焊接|没有焊接|仅展示|未见焊接|绘制|动画|机械臂|机器人", view.get("text", "")
    ):
        return "no_operation"
    quality = float(
        min(1, coverage)
        * min(1, extent / max(20 * noise, 1))
        * (1 - steps.max() / steps.sum())
    )
    return {
        "start": float(t0),
        "end": float(t1),
        "times": t.tolist(),
        "xy": (xy / np.array(size)).tolist(),
        "profile": sig,
        "mode": mode,
        "quality": quality,
        "support": support,
        "coverage": float(coverage),
        "noise": noise,
        "evidence": view.get("text", ""),
        "cue": cue["text"] if cue and "text" in cue else "",
        "width": size[0],
        "height": size[1],
        "observations": len(q),
    }


def extract(job):
    file, scenes, dest = job
    src = read(file)
    sha = src["sha256"]
    out = dest / file.name
    if out.exists() and read(out)["status"] != "error":
        return
    candidates = []
    reasons = Counter()
    if src["status"] == "tracked":
        z = np.array(src["points"])
        size = src["size"]
        scene = {}
        for channel in ("audio", "subtitles", "video"):
            scene.update(read(scenes / channel / file.name))
        cues = text_cues(scene)
        d = np.diff(z, axis=0)
        gaps = (d[:, 0] > 0.24) | (
            np.linalg.norm(d[:, 1:3], axis=1) > 0.085 * min(size)
        )
        for seq in np.split(z, np.flatnonzero(gaps) + 1):
            if len(seq) < 38 or np.ptp(seq[:, 0]) < 3.6:
                continue
            n = int(np.ceil(np.ptp(seq[:, 0]) / 8.5))
            for q in np.array_split(seq, n):
                try:
                    row = candidate(q, size, cues, scene["windows"])
                except (
                    ValueError,
                    IndexError,
                    FloatingPointError,
                    ZeroDivisionError,
                ) as e:
                    reasons["invalid_" + type(e).__name__] += 1
                    continue
                if isinstance(row, str):
                    reasons[row] += 1
                else:
                    candidates.append(row)
    save(
        out,
        {
            "sha256": sha,
            "number": src["number"],
            "id": src["id"],
            "status": src["status"],
            "reasons": dict(reasons),
            "frames": src.get("frames", 0),
            "unparsed": src.get("unparsed", 0.0),
            "views": src.get("views", 0),
            "hashes": src.get("hashes", []),
            "rows": candidates,
        },
    )


def screen(work, dest, workers):
    folder = dest / "candidates"
    folder.mkdir(exist_ok=True)
    scenes = work / "scenes" / "scene-v1-a5c28fada217"
    jobs = [
        (f, scenes, folder)
        for f in (dest / "tracks").glob("*.json")
        if not (folder / f.name).exists() or read(folder / f.name)["status"] == "error"
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(extract, jobs))
    print(len(jobs), "new scans", flush=True)


def select(rows):
    # At most three demonstrations per source. Prefer additional modes and rhythms.
    pool = sorted(rows, key=lambda r: (-r["quality"], r["start"]))
    chosen = []
    while pool and len(chosen) < 3:
        seen = {(r["mode"], r["profile"]["rhythm"]) for r in chosen}
        i = max(
            range(len(pool)),
            key=lambda j: (
                int((pool[j]["mode"], pool[j]["profile"]["rhythm"]) not in seen),
                pool[j]["quality"],
            ),
        )
        chosen.append(pool.pop(i))
    return sorted(chosen, key=lambda r: r["start"])


def stage(work, dest, workers):
    idx = read(work / "teaching/index.json")
    folder = dest / "corpus" / "frames"
    folder.mkdir(exist_ok=True, parents=True)
    seen = set()
    import time

    while True:
        screen(work, dest, workers)
        jobs = []
        for f in (dest / "candidates").glob("*.json"):
            if f in seen:
                continue
            item = read(f)
            if item["status"] == "error":
                continue
            seen.add(f)
            for i, row in enumerate(select(item["rows"]), 1):
                code = f"T{item['number']:04d}-{i:02d}"
                row.update(id=code, code=code, sha256=item["sha256"])
                path = inside(
                    Path(idx["directory"]), idx["clips"][item["id"]]["relative"]
                )
                jobs.append((path, row, folder))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(frame, jobs))
        print(len(seen), "processed", len(jobs), "new frames", flush=True)
        if len(seen) == len(idx["clips"]):
            break
        time.sleep(30)
    build(work, dest, workers)


def duplicate_groups(items):
    # Group likely repeated editions by several shared, nontrivial frames.
    index = defaultdict(list)
    group = {a["sha256"]: a["sha256"] for a in items}

    def find(k):
        while group[k] != k:
            group[k] = group[group[k]]
            k = group[k]
        return k

    for r in items:
        for h in set(r["hashes"]):
            if 10 <= int(h, 16).bit_count() <= 54:
                index[h].append(r["sha256"])
    counts = Counter()
    for hits in index.values():
        if 2 <= len(hits) <= 8:
            counts.update((i, j) for i in hits for j in hits if i < j)
    for (a, b), n in counts.items():
        if n >= 3:
            lo, hi = sorted((find(a), find(b)))
            group[hi] = lo
    return {k: find(k) for k in group}


def assign(items, seen):
    groups = duplicate_groups(items)
    old = {groups[s] for s in seen if s in groups}
    # Fixed independently of labels, error metrics or the number of usable clips.
    folds = {}
    for k, g in groups.items():
        v = (
            int(hashlib.sha256(("WLD-holdout-2026/" + g).encode()).hexdigest()[:8], 16)
            % 100
        )
        folds[k] = (
            "train" if g in old or v < 65 else ("validation" if v < 80 else "test")
        )
    return groups, folds


def frame(job):
    path, row, folder = job
    dest = folder / (row["id"] + ".jpg")
    record = dest.with_suffix(".json")
    if record.exists() and dest.is_file():
        known = read(record)
        if (
            known["target"] == row["times"][15]
            and known["source"] == row["sha256"]
            and digest(dest) == known["sha"]
        ):
            return known["sha"], known["time"]
    with av.open(
        str(path), format="mov", options={"protocol_whitelist": "file"}
    ) as src:
        v = src.streams.video[0]
        v.thread_count = 1
        lo, mid, hi = [row["times"][i] for i in (0, 15, 31)]
        src.seek(int(mid / v.time_base), stream=v, backward=True)
        for f in src.decode(v):
            if f.time is None or f.time < mid:
                continue
            if not lo <= f.time <= hi:
                break
            img = f.reformat(
                width=row["width"], height=row["height"], format="bgr24", threads=1
            ).to_ndarray()
            if not cv2.imwrite(str(dest), img):
                raise OSError(str(dest))
            sha = digest(dest)
            save(
                record,
                {
                    "sha": sha,
                    "time": float(f.time),
                    "target": mid,
                    "source": row["sha256"],
                },
            )
            return sha, float(f.time)
    raise ValueError(row["code"] + " missing observed frame")


def describe_context(row):
    text = row["evidence"]
    # Only code visual conditions supported by time-aligned evidence.
    scene = next(
        (
            v
            for pattern, v in [
                ("边缘|边角|拐角", "边缘区域"),
                ("缝隙|接缝|间隙|焊缝", "接缝区域"),
                ("立焊|垂直", "竖向区域"),
                ("管道|钢管|管壁", "管状表面"),
            ]
            if re.search(pattern, text)
        ),
        "局部操作区",
    )
    direction = next(
        (
            v
            for pattern, v in [
                ("向上|下往上|下向上", "向上推进"),
                ("向下|上往下|上向下", "向下推进"),
                ("左右|来回|往复", "横向往复"),
                ("沿着|沿焊|沿工", "沿线推进"),
            ]
            if re.search(pattern, text)
        ),
        "方向未明",
    )
    p = row["profile"]
    return {
        "scene": scene,
        "move": row["mode"],
        "intent": direction,
        "boundary": "低速停留占优" if p["dwell"] >= 0.22 else "持续移动占优",
    }


def make_prior(rows):
    graph = {"nodes": [], "edges": []}
    nodes = {}

    def node(kind, name, r):
        if (kind, name) not in nodes:
            key = "n" + str(len(nodes))
            graph["nodes"].append({"id": key, "name": name, "kind": kind})
            nodes[kind, name] = key
        return nodes[kind, name]

    if any(r["split"] != "train" for r in rows):
        raise ValueError("held-out source in graph")
    for r in rows:
        h = r["concept"]
        src = node("窗口", r["code"], r)
        move = node("动作", r["mode"], r)
        for start, to, label in [
            (src, node("模式", r["mode"], r), "手法归属"),
            (src, node("情境", h["scene"], r), "处于"),
            (src, move, "体现"),
            (move, node("方向线索", h["intent"], r), "意图假设"),
        ]:
            graph["edges"].append(
                {
                    "source": start,
                    "target": to,
                    "relation": label,
                    "code": r["code"],
                    "split": "train",
                }
            )
    augment(graph, rows, node)
    return graph


def build(work, dest, workers):
    idx = read(work / "teaching/index.json")
    corpus = dest / "corpus"
    folder = corpus / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    items = [
        read(dest / "candidates" / (r["sha256"] + ".json"))
        for r in idx["clips"].values()
    ]
    previous = {
        r["sha256"]
        for r in read(work / "agent-runs/WLD-AGENT-1797177770/graph.json")["rows"]
    }
    groups, folds = assign(items, previous)
    ledger = []
    rows = []
    taken = set()
    for item in sorted(items, key=lambda x: (-len(x["rows"]), x["number"])):
        source = item["sha256"]
        assert idx["clips"][item["id"]]["sha256"] == source
        dup = groups[source] in taken
        picks = select(item["rows"]) if not dup else []
        disposition = item["status"]
        if disposition == "tracked":
            disposition = "duplicate" if dup else "quality"
        if picks:
            disposition = folds[source]
            taken.add(groups[source])
        record = {k: v for k, v in item.items() if k not in ("rows", "hashes")}
        record.update(
            split=disposition,
            candidates=len(item["rows"]),
            kept=len(picks),
            sourceGroup=groups[source],
        )
        ledger.append(record)
        for i, row in enumerate(picks, 1):
            code = f"T{item['number']:04d}-{i:02d}"
            row.update(
                video=item["id"],
                id=code,
                code=code,
                sha256=source,
                split=disposition,
                concept=describe_context(row),
            )
            rows.append(row)
    if any(a["status"] == "error" for a in items):
        raise ValueError("unresolved scan errors")
    rows.sort(key=lambda r: r["code"])
    save(corpus / "sources.json", sorted(ledger, key=lambda x: x["number"]))
    jobs = [
        (
            inside(Path(idx["directory"]), idx["clips"][r["video"]]["relative"]),
            r,
            folder,
        )
        for r in rows
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, (sha, t) in zip(rows, pool.map(frame, jobs), strict=True):
            row.update(frame_sha256=sha, frame_time=t)
    print(Counter(r["split"] for r in rows), flush=True)
    train = [r for r in rows if r["split"] == "train"]
    model = decompose(train, steps=24)
    for r in train:
        r["motion"]["signatures"]["rhythm"] = r["profile"]["rhythm"]
    prior = make_prior(train)
    save(corpus / "prior.json", prior)
    save(
        corpus / "graph.json",
        {
            "id": corpus.name,
            "rows": rows,
            "kinetic": model,
            "prior_sha256": digest(corpus / "prior.json"),
        },
    )
    for fold in ["train", "validation", "test"]:
        part = [r for r in rows if r["split"] == fold]
        save(corpus / (fold + ".json"), part)
        print(
            fold,
            len({r["sha256"] for r in part}),
            Counter(r["mode"] for r in part),
            Counter(r["profile"]["rhythm"] for r in part),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--stage", action="store_true")
    args = parser.parse_args()
    if args.stage:
        stage(args.work, args.dest, args.workers)
        raise SystemExit
    screen(args.work, args.dest, args.workers)
    if args.build:
        build(args.work, args.dest, args.workers)
