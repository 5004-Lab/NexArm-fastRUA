"""Read teaching footage, keep time-coded visual detections, never bridge shots."""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import av
import cv2
import numpy as np

from ..files import digest, inside, read, save
from ..studio.technique import arc_center
from ..studio.tracking import _drift


def intervals(scenes, r):
    parts = {}
    for channel in ("audio", "subtitles", "video"):
        item = read(scenes / channel / (r["sha256"] + ".json"))
        if item["sha256"] != r["sha256"] or (
            channel != "video" and not item.get("complete")
        ):
            raise ValueError("incomplete scene analysis")
        parts.update(item)
    windows = parts["windows"]
    active = []
    for w in windows:
        text = w.get("text", "") + str(w.get("action", ""))
        if w.get("activity") != "操作" or re.search(
            "机械臂|自动焊机|机器人|动画|演示图", text
        ):
            continue
        if not re.search("焊|弧光|火花|熔池|熔化|熔融", text):
            continue
        if active and w["start"] <= active[-1][1] + 0.01:
            active[-1][1] = w["end"]
        else:
            active.append([w["start"], w["end"]])
    return (
        windows,
        active,
        max(0, r["end"] - windows[-1]["end"]) if windows else r["end"],
    )


def scan(args):
    dest, scenes, root, r = args
    cv2.setNumThreads(1)
    out = dest / (r["sha256"] + ".json")
    if out.exists() and read(out)["status"] != "error":
        return read(out)["status"]
    stats = {
        "sha256": r["sha256"],
        "id": r["id"],
        "number": r["number"],
        "status": "pending",
    }
    try:
        path = inside(root, r["relative"])
        if path.stat().st_size != r["size"] or digest(path) != r["sha256"]:
            raise ValueError("file has changed")
        views, spans, missing = intervals(scenes, r)
        stats.update(views=len(views), spans=spans, unparsed=missing)
        if not spans:
            stats["status"] = "no_operation"
        else:
            with av.open(
                str(path), format="mov", options={"protocol_whitelist": "file"}
            ) as src:
                v = src.streams.video[0]
                v.thread_count = 1
                scale = min(1.0, 448 / max(v.width, v.height))
                width, height = [int(q * scale) // 2 * 2 for q in (v.width, v.height)]
                shift = np.zeros(2)
                anchor = None
                last = -1.0
                before = None
                points = []
                fingerprints = []
                index = 0
                count = 0
                scaler = av.video.reformatter.VideoReformatter()
                for f in src.decode(v):
                    if f.pts is None:
                        continue
                    t = float(f.time)
                    if t - last < 0.057:
                        continue
                    while index < len(spans) and t >= spans[index][1]:
                        index += 1
                    if index >= len(spans):
                        break
                    if t < spans[index][0]:
                        continue
                    if t - last > 0.23:
                        before = None
                    last = t
                    img = scaler.reformat(
                        f, width=width, height=height, format="bgr24", threads=1
                    ).to_ndarray()
                    count += 1
                    if count % 28 == 1:
                        tiny = cv2.resize(
                            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                            (9, 8),
                            interpolation=cv2.INTER_AREA,
                        )
                        fingerprints.append(
                            np.packbits(tiny[:, 1:] > tiny[:, :-1]).tobytes().hex()
                        )
                    xy = arc_center(img)
                    if xy is None:
                        before = None
                        continue
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    delta = None
                    if before is not None and np.mean(gray[::8, ::8] > 50) > 0.24:
                        delta = _drift(before, gray, anchor)
                    if delta is not None:
                        shift += delta
                    before = gray
                    anchor = np.asarray(xy)
                    points.append(
                        [
                            round(t, 6),
                            *np.round(anchor, 4),
                            *np.round(anchor - shift, 4),
                            int(delta is not None),
                        ]
                    )
                stats.update(
                    size=[width, height],
                    points=points,
                    frames=count,
                    hashes=fingerprints,
                    status="tracked" if len(points) >= 36 else "low_support",
                )
    except (av.error.FFmpegError, OSError, ValueError, cv2.error, KeyError) as e:
        stats.update(status="error", message=str(e)[:200])
    save(out, stats)
    return stats["status"]


def run(work, dest, workers, short_first=False):
    index = read(work / "teaching/index.json")
    root = Path(index["directory"])
    scenes = work / "scenes" / "scene-v1-a5c28fada217"
    dest.mkdir(parents=True, exist_ok=True)
    jobs = [
        (dest, scenes, root, dict(r, number=i))
        for i, r in enumerate(index["clips"].values(), 1)
    ]
    jobs.sort(key=lambda x: x[3]["end"], reverse=not short_first)
    from collections import Counter

    counts = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(scan, x) for x in jobs]
        for i, f in enumerate(as_completed(tasks), 1):
            counts[f.result()] += 1
            if i % 50 == 0 or i == len(jobs):
                print(i, dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--short-first", action="store_true")
    a = parser.parse_args()
    run(a.work, a.dest, a.workers, a.short_first)
