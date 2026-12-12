"""Discover image-plane motion patterns from human clips, with traceable evidence."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import pdist, squareform

from ..files import encode, key, read, save
from .records import catalog, pick

VERSION = "WLD-OBS-002"
TRACKER = "WLD-OBS-001"
FEATURES = ("advance", "lateral", "slow")
MIN_SIGNAL_NOISE = 8.0


def _windows(t, xy, noise):
    """Find breakpoints by penalized piecewise linear fits on both observed axes."""
    n = len(t)
    minimum = max(7, int(np.ceil(0.5 / np.median(np.diff(t)))))
    if n < 2 * minimum:
        return [(0, n)]
    # Prefix sums for the two separate regressions on shared time knots.
    data = np.column_stack((t, t * t, xy, xy * t[:, None], xy**2))
    sums = np.vstack((np.zeros(data.shape[1]), np.cumsum(data, axis=0)))
    loss = np.full(n + 1, np.inf)
    loss[0] = 0
    prev = np.zeros(n + 1, dtype=int)
    # Four regression parameters and one breakpoint per added segment.
    penalty = 5 * np.log(n) * max(noise, 0.004) ** 2
    for end in range(minimum, n + 1):
        start = np.arange(end - minimum + 1)
        size = (end - start)[:, None]
        acc = sums[end] - sums[start]
        st, stt, p, pt, pp = np.split(acc, [1, 2, 4, 6], axis=1)
        sse = (
            pp
            - p * p / size
            - (pt - st * p / size) ** 2 / np.maximum(stt - st * st / size, 1e-12)
        )
        costs = loss[start] + sse.sum(axis=1).clip(min=0) + penalty
        i = int(np.argmin(costs))
        prev[end], loss[end] = i, costs[i]
    result = []
    while n:
        i = int(prev[n])
        result.append((i, n))
        n = i
    return result[::-1]


def segment(times, points, noise):
    """All spatial features are relative to the observed displacement, never a TCP."""
    t, p = np.asarray(times, float), np.asarray(points, float)
    if (
        len(t) < 12
        or p.shape != (len(t), 2)
        or not np.isfinite(p).all()
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("缺少连续的观测时间或图像坐标")
    length = np.linalg.norm(p[-1] - p[0])
    if length < max(6, MIN_SIGNAL_NOISE * noise):
        raise ValueError("位移相对跟踪噪声过小")
    x, y = (p[-1] - p[0]) / length
    local = (p - p[0]) @ np.array([[x, -y], [y, x]]) / length
    smooth = gaussian_filter1d(local, sigma=1.2, axis=0, mode="nearest")
    tau = (t - t[0]) / (t[-1] - t[0])
    velocity = np.gradient(smooth, tau, axis=0)
    rows = []
    for i, j in _windows(tau, smooth, noise / length):
        q = smooth[i:j]
        f = {
            "advance": float((q[-1, 0] - q[0, 0]) / (tau[j - 1] - tau[i])),
            "lateral": float(np.ptp(q[:, 1])),
            "slow": float(np.mean(np.abs(velocity[i:j, 0]) < 0.25)),
        }
        rows.append(
            {
                "start": float(t[i]),
                "end": float(t[j - 1]),
                "count": j - i,
                "features": f,
                "curve": np.column_stack((t[i:j], q)).round(6).tolist(),
            }
        )
    return rows


def observe(path, row, fixed, roi, progress):
    from .tracking import track

    pieces, runs = [], []
    for raw, filtered, noise, length, area, w, h in track(path, roi, fixed, progress):
        t = raw[:, 0]
        region = len(runs)
        runs.append(
            {
                "roi": area,
                "start": float(t[0]),
                "end": float(t[-1]),
                "noise_px": float(noise),
                "displacement_px": float(length),
                "support": float(raw[:, 5].mean()),
                "width": w,
                "height": h,
                "trace": np.column_stack((t, raw[:, 1] / w, raw[:, 2] / h))
                .round(6)
                .tolist(),
                "measured": np.column_stack((t, raw[:, 1:5], filtered))
                .round(5)
                .tolist(),
            }
        )
        for part in segment(t, filtered, noise):
            start = part["start"]
            part.update(
                id=f"{row['id']}-T{round(start * 1000)}",
                clip=row["id"],
                index=len(pieces) + 1,
                run=region,
                source_id=row["source_id"],
                source_start=row["start"] + start,
                source_end=row["start"] + part["end"],
            )
            pieces.append(part)
    return {"segments": pieces, "intervals": runs, "fixed": bool(fixed)}


def classify(rows, sources):
    """Complete linkage with a data-selected cut. Count different source files only."""
    for row in rows:
        row["pattern"] = None
    if len(rows) < 3 or len(set(sources.values())) < 2:
        return []
    x = np.array([[item["features"][k] for k in FEATURES] for item in rows])
    # A constant or low-resolution feature must not dominate distance.
    scale = np.maximum(
        np.quantile(x, 0.75, axis=0) - np.quantile(x, 0.25, axis=0), [0.25, 0.01, 0.1]
    )
    d = pdist(x / scale)
    matrix = squareform(d)
    if not d.max():
        groups = np.ones(len(x), int)
    else:
        tree = linkage(d, method="complete")
        best, groups = 0.0, None
        for cut in np.unique(tree[:, 2])[-8:-1]:
            labels = fcluster(tree, cut, criterion="distance")
            sets = [np.flatnonzero(labels == k) for k in np.unique(labels)]
            if not 2 <= len(sets) <= min(8, len(x) - 1):
                continue
            scores = []
            for idx in sets:
                if len(idx) == 1:
                    scores.append(0.0)
                    continue
                same = matrix[np.ix_(idx, idx)].sum(1) / (len(idx) - 1)
                other = np.min(
                    [matrix[np.ix_(idx, j)].mean(1) for j in sets if j is not idx],
                    axis=0,
                )
                scores.extend(
                    (other - same) / np.maximum(np.maximum(other, same), 1e-12)
                )
            score = float(np.mean(scores))
            if score > best:
                best, groups = score, labels
        if groups is None:
            return []
    found = []
    for k in np.unique(groups):
        ids = np.flatnonzero(groups == k)
        origins = {sources[rows[i]["clip"]] for i in ids}
        if len(origins) < 2:
            continue
        # Weight each original video once, irrespective of the number of cuts.
        values = np.array(
            [
                np.median(x[[i for i in ids if sources[rows[i]["clip"]] == s]], axis=0)
                for s in sorted(origins)
            ]
        )
        center = np.median(values, axis=0)
        medoid = int(ids[np.argmin(np.linalg.norm((x[ids] - center) / scale, axis=1))])
        found.append(
            {
                "sources": len(origins),
                "clips": len({rows[i]["clip"] for i in ids}),
                "members": [rows[i]["id"] for i in ids],
                "representative": rows[medoid]["id"],
                "features": dict(zip(FEATURES, center.tolist())),
                "spread": dict(
                    zip(FEATURES, np.median(abs(values - center), axis=0).tolist())
                ),
            }
        )
    found.sort(key=lambda a: (-a["sources"], -len(a["members"]), a["representative"]))
    for mode in found:
        mode["id"] = (
            "M-" + sha256(encode(sorted(mode["members"])).encode()).hexdigest()[:10]
        )
        for row in rows:
            if row["id"] in mode["members"]:
                row["pattern"] = mode["id"]
    return found


def align(clip, result, warning):
    """Join on presentation time without interpolating across gaps or making causal claims."""
    clip["model"] = result.get("model")
    clip["model_version"] = result.get("version")
    clip["precision"] = result.get("precision", "bf16" if clip["model"] else None)
    clip["windows"] = result.get("windows", [])
    if result.get("transcribed"):
        clip["speech_model"] = result["speech_model"]
        clip["transcript"] = result["transcript"]
    if result.get("ocr_complete"):
        clip["ocr_model"] = result["ocr_model"]
        clip["captions"] = result["captions"]
    clip["interpret_error"] = result.get("error") or (
        None if clip["windows"] else warning
    )
    for i, w in enumerate(clip["windows"]):
        w["id"] = f"{clip['id']}-V{i}"
        w["source_start"] = round(clip["start"] + w["start"], 5)
        w["source_end"] = round(clip["start"] + w["end"], 5)
        w["measurements"] = []
        for j, span in enumerate(clip["intervals"]):
            if span["end"] < w["start"] or span["start"] >= w["end"]:
                continue
            points = [p for p in span["measured"] if w["start"] <= p[0] < w["end"]]
            if len(points) < 2:
                continue
            a, b = points[0], points[-1]
            w["measurements"].append(
                {
                    "run": j,
                    "start": a[0],
                    "end": b[0],
                    "count": len(points),
                    "du_px": round(b[5] - a[5], 3),
                    "dv_px": round(b[6] - a[6], 3),
                }
            )
    for part in clip["segments"]:
        linked = [
            w
            for w in clip["windows"]
            if w["start"] < part["end"] and w["end"] > part["start"] and w.get("text")
        ]
        part["windows"] = [w["id"] for w in linked]
        part["eligible"] = any(
            w["activity"] == "操作" and w["human"] == "可见" for w in linked
        )
        part["pattern"] = None


def graph(clips, patterns):
    nodes, edges = [], []

    def edge(src, relation, dst):
        edges.append([src, relation, dst])

    for clip in clips:
        uid = clip["id"]
        nodes.append(
            {
                "id": uid,
                "kind": "video",
                "label": clip["source_id"],
                "sha256": clip["sha256"],
            }
        )
        for field, kind, rel in (
            ("process", "context", "工况"),
            ("caption", "text", "描述"),
        ):
            if clip.get(field):
                nodes.append(
                    {"id": uid + "-" + field, "kind": kind, "label": clip[field]}
                )
                edge(uid, rel, uid + "-" + field)
        for window in clip.get("windows", []):
            if window.get("text"):
                nodes.append(
                    {
                        "kind": "interpretation",
                        "model": clip["model"],
                        "version": clip["model_version"],
                        "precision": clip["precision"],
                        **window,
                    }
                )
                edge(uid, "时段解读", window["id"])
        for part in clip["segments"]:
            node = part["id"]
            nodes.append(
                dict(
                    id=node,
                    kind="primitive",
                    **pick(part, "start end features clip eligible"),
                )
            )
            edge(uid, "观测", node)
            for text_id in part.get("windows", []):
                edge(text_id, "时间重叠", node)
            if part["pattern"]:
                edge(node, "归入", part["pattern"])
        for a, b in zip(clip["segments"], clip["segments"][1:]):
            if a["run"] == b["run"]:
                edge(a["id"], "后续", b["id"])
        for note in clip.get("notes", []):
            nid = uid + "-" + note["revision"]
            nodes.append(dict(id=nid, kind="note", **note))
            edge(uid, "专家讲解", nid)
            for part in clip["segments"]:
                if note["start"] < part["end"] and note["end"] > part["start"]:
                    edge(
                        nid, "复核讲解" if note["reviewed"] else "待核讲解", part["id"]
                    )
    for mode in patterns:
        nodes.append(dict(kind="experience", **mode))
        for k, v in mode["features"].items():
            nid = mode["id"] + "-" + k
            nodes.append({"id": nid, "kind": "feature", "name": k, "value": v})
            edge(mode["id"], "中位数", nid)
    return {"nodes": nodes, "edges": edges}


def candidates(rec):
    # Archived clips use their existing inclusion policy. All imports are analyzed,
    # including clips having no caption, quality labels or previous observation.
    # A mounted library can be large. Only explicit selections, notes or ROIs
    # add its originals to discovery. Scan the three small marker folders once.
    chosen = {
        p.stem
        for group in ("included", "regions")
        for p in (rec.work / group).glob("*.json")
        if p.is_file()
    }
    chosen.update(p.name for p in (rec.work / "notes").glob("*") if p.is_dir())
    return [
        r
        for _, r in sorted(rec.clips().items())
        if r.get("kind") == "archive_rgb"
        and (
            r.get("imported")
            or r.get("quality") in ("whole", "partial")
            or r["id"] in chosen
        )
    ]


def prepare(rec, rows, edits=None):
    index = rec.study / "01_sources/index.json"
    sources = {s["id"]: s for s in read(index)} if index.is_file() else {}
    inputs = []
    for row in rows:
        uid = row["id"]
        path = rec.work / "regions" / (key(uid) + ".json")
        roi = read(path)["roi"] if path.exists() else None
        if edits and uid == edits["id"]:
            roi = edits.get("roi")
        fixed = bool(sources.get(row["source_id"], {}).get("static"))
        notes = [
            pick(n, "revision start end primitive condition text reason reviewed")
            for n in rec.annotations(uid)
            if n["clip_sha256"] == row["sha256"]
        ]
        inputs.append(
            {
                **pick(
                    row,
                    "id source_id source_sha256 sha256 process caption split start end title imported",
                ),
                "roi": roi,
                "static": fixed,
                "notes": notes,
            }
        )
    return inputs


def signature(inputs):
    return sha256(encode([VERSION, inputs]).encode()).hexdigest()


def _model(worker, directory, files):
    from . import scenes

    rec = worker.rec
    ready, pending = {}, []
    for f in files:
        data = scenes.lookup(rec.work, "video", f["sha256"])
        if data and data["complete"]:
            ready[f["id"]] = scenes.report(rec, f["id"])
        else:
            pending.append(f)
    if not pending:
        return ready, None
    more, warning = _legacy_model(worker, directory, pending)
    return {**ready, **more}, warning


def _legacy_model(worker, directory, files):
    import os
    import subprocess
    import sys

    from ... import ROOT

    if not files:
        return {}, None
    rec = worker.rec
    if not (rec.base / "model.safetensors").is_file():
        return {}, "未挂载视频理解模型"
    worker.update(stage="interpret", step=0, total=len(files))
    save(
        directory / "inputs.json",
        {
            "base": str(rec.base.resolve()),
            "files": files,
            "cache": str(rec.work / "interpret"),
        },
    )
    with (directory / "model.log").open("w", encoding="utf8") as log:
        code = subprocess.call(
            [
                sys.executable,
                "-m",
                "nexarm_fastrua.weld_rua.studio.interpret",
                str(directory.resolve()),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            env=dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUTF8="1"),
        )
    path = directory / "interpretations.json"
    return (read(path) if path.exists() else {}), (
        "部分模型解读失败，已保留轨迹结果" if code else None
    )


def snapshot(rec):
    return catalog(rec.work / "jobs", "JOB-", "discovery.json")


def diff(old, new):
    a = {v["id"]: v for v in old["nodes"]}
    b = {v["id"]: v for v in new["nodes"]}
    before = {tuple(v) for v in old["edges"]}
    after = {tuple(v) for v in new["edges"]}
    return {
        "added": sorted(b.keys() - a.keys()),
        "removed": sorted(a.keys() - b.keys()),
        "changed": sorted(k for k in a.keys() & b.keys() if a[k] != b[k]),
        "edges_added": len(after - before),
        "edges_removed": len(before - after),
    }


def run(worker, directory, edits=None):
    from .media import exclusive

    with exclusive(worker.rec.work):
        return _run(worker, directory, edits)


def _run(worker, directory, edits):
    rec = worker.rec
    previous = snapshot(rec)
    prior = read(previous[0] / "discovery.json") if previous else None
    if edits:
        uid = key(edits["id"])
        rec.clips()[uid]
        roi = edits.get("roi")
        if roi and (
            len(roi) != 4
            or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)
        ):
            raise ValueError("工作区坐标无效")
        save(rec.work / "regions" / (uid + ".json"), {"roi": roi})
    inputs = prepare(rec, candidates(rec))
    if not inputs:
        raise ValueError("请先导入视频")
    total = len(inputs)
    worker.update(stage="screen", total=total, step=0)
    clips, files = [], []
    reused = 0
    for i, row in enumerate(inputs):
        uid = row["id"]
        worker.update(stage="track", step=i, clip=uid, second=0)
        try:
            path = rec.video(uid, row)
            files.append(
                {"id": uid, "path": str(path.resolve()), "sha256": row["sha256"]}
            )
            cache_key = sha256(
                encode(
                    [TRACKER, uid, row["sha256"], row["static"], row["roi"]]
                ).encode()
            ).hexdigest()
            path_cache = rec.work / "observations" / (cache_key + ".json")
            if path_cache.is_file() and (not edits or uid != edits["id"]):
                obs = read(path_cache)
                reused += 1
            else:
                obs = observe(
                    path,
                    row,
                    row["static"],
                    row["roi"],
                    lambda t: worker.update(second=round(t, 2)),
                )
                save(path_cache, obs)
            item = {**row, **obs}
            if not item["segments"]:
                item["reason"] = "缺少可稳定跟踪的连续位移"
        except Exception as exc:  # noqa: BLE001 - isolate decoding failures within the batch.
            import traceback

            with (directory / "tracking.log").open("a", encoding="utf8") as f:
                traceback.print_exc(file=f)
            item = {
                **row,
                "intervals": [],
                "segments": [],
                "reason": str(exc)[:120]
                if isinstance(exc, ValueError)
                else "视频或跟踪数据不可用",
            }
        clips.append(item)
        worker.update(step=i + 1, reused=reused)
    explanations, warning = _model(worker, directory, files)
    worker.update(stage="cluster", step=total, total=total)
    last = {c["id"]: c for c in prior["clips"]} if prior else {}
    available = {f["id"] for f in files}
    for clip in clips:
        result = explanations.get(clip["id"], {})
        old = last.get(clip["id"])
        if (
            not result.get("windows")
            and old
            and old["sha256"] == clip["sha256"]
            and old.get("windows")
            and old["id"] in available
        ):
            clip["interpret_from"] = prior["id"]
            result = {
                "model": old["model"],
                "version": old["model_version"],
                "precision": old.get("precision", "bf16"),
                "windows": old["windows"],
                "error": result.get("error") or warning,
            }
        align(clip, result, warning)
    if not warning and any(
        c.get("interpret_error") or any(w.get("error") for w in c["windows"])
        for c in clips
    ):
        warning = "部分时段未解读，请在对应视频的时序解读中查看原因。"
    parts = [p for clip in clips for p in clip["segments"]]
    patterns = classify(
        [p for p in parts if p["eligible"]],
        {c["id"]: c["source_sha256"] for c in clips},
    )
    worker.update(stage="graph")
    if signature(prepare(rec, candidates(rec))) != signature(inputs):
        raise ValueError("输入发生变化，请重新分析")
    knowledge = graph(clips, patterns)
    delta = diff(prior["graph"] if prior else {"nodes": [], "edges": []}, knowledge)
    report = {
        "id": directory.name,
        "version": VERSION,
        "signature": signature(inputs),
        "parent": prior["id"] if prior else None,
        "changes": delta,
        "warning": warning,
        "counts": {
            "archive": len(rec.clips()),
            "candidates": total,
            "accepted": sum(bool(c["segments"]) for c in clips),
            "sources": len({c["source_sha256"] for c in clips if c["segments"]}),
            "segments": len(parts),
            "patterns": len(patterns),
            "decoded": sum(bool(w.get("text")) for c in clips for w in c["windows"]),
            "reused": reused,
        },
        "clips": clips,
        "patterns": patterns,
        "graph": knowledge,
    }
    save(directory / "discovery.json", report)
    return directory.name


def latest(rec, uid=""):
    runs = snapshot(rec)
    names = [d.name for d in runs]
    if uid and uid not in names:
        raise FileNotFoundError
    if not runs:
        return None
    data = read(runs[names.index(uid) if uid else 0] / "discovery.json")
    data["stale"] = data["signature"] != signature(prepare(rec, candidates(rec)))
    data["versions"] = names
    return data
