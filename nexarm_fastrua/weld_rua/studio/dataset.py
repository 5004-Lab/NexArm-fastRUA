"""Build the motion pilot from recorded tracks. Keep source text out of the model input."""

from __future__ import annotations

import hashlib
import re
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from ..files import encode, inside
from . import scenes, technique

CLASSES = ("straight", "zigzag", "crescent", "triangle")
STEPS = 64


def document(scene):
    """Full utterances, independent of the eight-second vision windows."""
    entries = []
    for field, channel in (
        ("transcript", "语音"),
        ("captions", "字幕"),
        ("windows", "画面描述"),
    ):
        if channel == "画面描述" and entries:
            break
        previous = {}
        for item in sorted(scene.get(field) or [], key=lambda x: x["start"]):
            text = (item.get("text") or item.get("action") or "").strip()
            if not text:
                continue
            start, end = item["start"], item["end"]
            if channel == "字幕":
                # Do not repeat on-screen ASR during spoken paragraphs.
                if any(
                    p["source"] == "语音" and p["start"] < end and p["end"] > start
                    for p in entries
                ):
                    continue
                if text in previous and previous[text]["end"] + 0.5 >= start:
                    previous[text]["end"] = max(previous[text]["end"], end)
                    continue
            row = {"start": start, "end": end, "text": text, "source": channel}
            previous[text] = row
            entries.append(row)
    return sorted(entries, key=lambda x: x["start"])


def sample(segment, index, uid):
    label = segment["label"]
    evidence = segment.get("evidence") or {}
    row = {
        "id": f"{uid}-{index + 1:03d}",
        "video": uid,
        "index": index,
        "start": segment["start"],
        "end": segment["end"],
        "label": label,
        "features": segment.get("features"),
        "reason": segment.get("reason") or "",
        "split": "excluded",
        "evidence": "轨迹" if evidence.get("shape") == label else "讲解辅助",
    }
    if label not in CLASSES:
        return row
    trace = np.asarray(segment.get("trace") or [], dtype=float)
    if (
        trace.ndim != 2
        or trace.shape[0] < 2
        or trace.shape[1] < 3
        or not np.isfinite(trace[:, :3]).all()
        or not np.all(np.diff(trace[:, 0]) > 0)
    ):
        row["reason"] = "轨迹缺失或时间无效"
        return row
    times = trace[:, 0]
    grid = np.linspace(times[0], times[-1], STEPS)
    xy = np.column_stack([np.interp(grid, times, axis) for axis in trace[:, 1:3].T])
    scale = float(np.ptp(xy, axis=0).max())
    if scale <= 0:
        row["reason"] = "轨迹无有效位移"
        return row
    row.update(
        trace=trace[:, :3].tolist(),
        x=((xy - xy[0]) / scale).round(7).tolist(),
        y=CLASSES.index(label),
        scale_px=scale,
    )
    if evidence.get("scene_disagreement"):
        row.update(split="review", reason="画面与识别证据冲突")
    else:
        row["split"] = "train"
    return row


def partition(rows):
    """Hold out complete videos. Never remove a class from the training split."""
    by_source = {}
    for row in rows:
        if row["split"] == "train":
            by_source.setdefault(row["video"], Counter())[row["label"]] += 1
    total = sum(by_source.values(), Counter())
    # Prefer label coverage over exact split size on a very small corpus.
    held, val = Counter(), set()
    for label in CLASSES:
        if held[label]:
            continue
        candidates = [
            (abs(counts[label] - 0.2 * total[label]), sum(counts.values()), uid)
            for uid, counts in by_source.items()
            if uid not in val
            and counts[label]
            and all(held[k] + counts[k] < total[k] for k in counts)
        ]
        if candidates:
            uid = min(candidates)[2]
            val.add(uid)
            held.update(by_source[uid])
    for row in rows:
        if row["video"] in val and row["split"] == "train":
            row["split"] = "validation"


def archive(rec, version):
    if not re.fullmatch(r"WLD-MOTION-[0-9a-f]{16}", version):
        raise ValueError("Invalid dataset version")
    return inside(rec.work, "datasets/" + version + ".zip")


def publish(path: Path, data):
    if path.is_file():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        target = Path(temp) / path.name
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as bundle:

            def write(name, records):
                bundle.writestr(
                    name + ".jsonl", "".join(encode(r) + "\n" for r in records)
                )

            for split in ("train", "validation"):
                write(split, (r for r in data["rows"] if r["split"] == split))
            write("sources", data["sources"])
            write(
                "selection",
                (
                    {k: v for k, v in r.items() if k not in ("x", "trace")}
                    for r in data["rows"]
                ),
            )
            bundle.writestr(
                "manifest.json",
                encode({k: v for k, v in data.items() if k not in ("rows", "sources")}),
            )
        target.replace(path)


def build(rec):
    clips = rec.clips()
    index = technique.report(rec)
    sources, rows, hashes = [], [], set()
    for entry in index["clips"]:
        uid = entry["id"]
        if entry["sha256"] in hashes:
            continue
        motion = technique.report(rec, uid)
        if not motion or motion["sha256"] != entry["sha256"]:
            continue
        scene = scenes.report(rec, uid)
        if scene["sha256"] != motion["sha256"]:
            continue
        hashes.add(motion["sha256"])
        clip = clips[uid]
        serial = re.match(r"\d+", (clip.get("title") or "").strip())
        folder = re.match(r"\d+", (clip.get("folder") or "").strip())
        number = (
            f"{folder[0]}-{serial[0]}"
            if folder and serial and clip.get("dataset") == "teaching"
            else uid.removeprefix("WLD-HMN-")
        )
        sources.append(
            {
                "id": uid,
                "number": number,
                "sha256": motion["sha256"],
                "seconds": motion["seconds"],
                "scene_version": scene["version"],
                "document": document(scene),
                "transcript": scene["transcript"],
                "captions": scene["captions"],
                "windows": [
                    {
                        k: w.get(k)
                        for k in ("start", "end", "text", "activity", "action")
                    }
                    for w in scene["windows"]
                ],
            }
        )
        rows.extend(sample(s, i, uid) for i, s in enumerate(motion["segments"]))
    partition(rows)
    data = {
        "schema": "motion-1",
        "motion_version": index["version"],
        "labels": index["labels"],
        "classes": list(CLASSES),
        "steps": STEPS,
        "supervision": "automatic",
        "inputs": "x: [64,2], local (s,d) relative to first point, divided by scale_px, uniform in time",
        "trace_columns": ["t_s", "s_px", "d_px"],
        "target": "y: index in classes",
        "counts": dict(Counter(r["split"] for r in rows)),
        "sources": sources,
        "rows": rows,
    }
    data["version"] = (
        "WLD-MOTION-" + hashlib.sha256(encode(data).encode()).hexdigest()[:16]
    )
    if rows:
        publish(archive(rec, data["version"]), data)
    return data
