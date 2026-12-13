"""Independent full-library observation audit. No writes to policy or splits."""
import argparse
import json
import os
import unicodedata
import math
import collections
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nexarm_fastrua.weld_rua.studio import scenes
from nexarm_fastrua.weld_rua.studio.records import Records


def examine(path):
    # Sample real observations across the complete timeline, never extrapolate a torch track.
    frames = []
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        stream.thread_count = 1
        duration = float(stream.duration * stream.time_base) if stream.duration else (src.duration or 0) / av.time_base
        for t in np.linspace(0.05, 0.95, 6) * duration:
            src.seek(int(t / stream.time_base) + (stream.start_time or 0), stream=stream)
            for f in src.decode(stream):
                if f.pts is None or (f.pts - (stream.start_time or 0)) * stream.time_base < t - .05:
                    continue
                pix = f.reformat(width=192, height=108, format="gray").to_ndarray()
                frames.append([float(np.mean(pix >= 250)), float(np.mean(pix <= 5)),
                               float(np.mean(np.abs(cv2.Sobel(pix, cv2.CV_32F, 1, 0))))])
                break
    if not frames:
        raise ValueError("no_decoded_sample")
    return [len(frames), *np.round(np.mean(frames, axis=0), 6).tolist()]


def tidy(rows, duration, channel, stats):
    """Retain channel provenance, including disagreements between ASR and OCR."""
    chunks = []
    keys = set()
    for row in rows:
        text = " ".join(unicodedata.normalize("NFKC", row.get("text") or "")
                        .replace("\u200b","").replace("\ufeff","").split())
        try:
            start, end = float(row["start"]), float(row["end"])
            if not (text and math.isfinite(start) and math.isfinite(end)):
                raise ValueError()
        except (ValueError, KeyError, TypeError):
            stats["invalid"] += 1
            continue
        lo, hi = max(0, start), min(duration, end)
        if lo >= hi:
            stats["invalid"] += 1
            continue
        if (lo, hi, text) in keys:
            stats["duplicate"] += 1
            continue
        keys.add((lo, hi, text))
        if lo != start or hi != end:
            stats["clipped"] += 1
        if text != row.get("text"):
            stats["normalized"] += 1
        chunks.append(dict(source=channel, start=lo, end=hi, text=text))
    cleaned = []
    for part in sorted(chunks,key=lambda p:(p["start"],p["end"])):
        if channel=="ocr" and cleaned and cleaned[-1]["text"]==part["text"] and part["start"]<=cleaned[-1]["end"]+0.15:
            cleaned[-1]["end"] = max(cleaned[-1]["end"],part["end"])
            stats["merged"] += 1
        else:
            cleaned.append(part)
    return cleaned


def audit(rec, dest, workers=8):
    root = dest.parent / "luminance"
    root.mkdir(parents=True, exist_ok=True)
    clips = [c for c in rec.clips().values() if c["kind"] == "archive_rgb"]

    def sample(c):
        key = c["sha256"]
        file = root / (key + ".json")
        try:
            if not file.exists():
                values = examine(rec.video(c["id"], c))
                file.write_text(json.dumps(values))
            return json.loads(file.read_text())
        except Exception as err:
            print(c["id"], type(err).__name__, str(err)[:100], flush=True)
            return None

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = list(pool.map(sample, clips))
    report, seen = [], set()
    stats = collections.Counter()
    private = dest.parent / "documents-qc1"
    private.mkdir(parents=True, exist_ok=True)
    def write(path, obj):
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",",":")))
        os.replace(temp, path)
    for c, image in zip(clips, frames):
        def get(k):
            return scenes.lookup(rec.work, k, c["sha256"]) or {}
        a, b, v = get("audio"), get("subtitles"), get("video")
        duration = float(c["end"] - c["start"])
        sha = c["sha256"]
        duplicate = sha in seen
        seen.add(sha)
        windows = [w for w in v.get("windows") or []
                   if 0 <= w.get("start",-1) < w.get("end",0) <= duration + .05]
        acts = [w for w in windows if w.get("activity") == "操作"] if v.get("complete") else []
        # Accumulate non-overlapping elapsed time. A partial video is not a full observation.
        activity_seconds = collections.Counter()
        stop = 0.
        if v.get("complete"):
            for window in sorted(windows, key=lambda w: w["start"]):
                start = max(stop, window["start"])
                end = min(duration, window["end"])
                if end > start:
                    activity_seconds[window.get("activity") or "不确定"] += end - start
                    stop = end
        speech = tidy(a.get("transcript") or [],duration,"asr",stats)
        subtitles = tidy(b.get("captions") or [],duration,"ocr",stats)
        stats["duplicateVideos"] += int(duplicate)
        stats["unique"] += int(not duplicate)
        usable = not duplicate and image and image[0] == 6 and max(image[1:3]) < .995
        stats["decodeOrExposure"] += int(not usable and not duplicate)
        stats["keptText"] += len(speech)+len(subtitles)
        # Separately stored private documents are never published by the web server.
        write(private / (sha + ".json"), dict(id=c["id"], sha256=sha, version="qc1",
              duration=duration, document=sorted(speech+subtitles,key=lambda x:x["start"]),
              complete=bool(v.get("complete")), actions=[dict(start=w["start"], end=min(w["end"],duration))
              for w in acts] if usable else []))
        def overlaps(w, stream):
            return any(t["start"] < w["end"] and t["end"] > w["start"] for t in stream)
        report.append(dict(id=c["id"], duration=round(c["end"]-c["start"], 3), frame=image,
                           speech=len(speech), captions=len(subtitles), windows=len(windows),
                           vision=bool(v.get("complete")), action=len(acts),
                           seconds={k: round(n, 5) for k, n in activity_seconds.items()},
                           spoken=sum(overlaps(w, speech) for w in acts),
                           captioned=sum(overlaps(w, subtitles) for w in acts),
                           both=sum(overlaps(w, speech) and overlaps(w, subtitles) for w in acts)))
    write(dest,dict(version=scenes.VERSION,rows=report,cleaning=dict(stats)))
    print("cleaning", dict(stats))
    print("observations", len(report), "frames", sum((x["frame"] or [0])[0] for x in report),
          "covered", sum(x["vision"] for x in report), "actions", sum(x["action"] for x in report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    rec = Records(root=args.root, study=args.root.resolve().parent)
    audit(rec, rec.work / "audits" / "corpus-evidence.json", args.workers)
