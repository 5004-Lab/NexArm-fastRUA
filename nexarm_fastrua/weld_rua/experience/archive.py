"""Build a traceable video ledger. Neither a glint nor an edit is a TCP label."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from ..files import digest, inside, key, read, save
from .motion import describe, relative_xy

VISIBLE = [True, True, False, False, False]


def stable_interval(track, static=False):
    """Select at most one uninterrupted interval per shot. Never join shots.

    Conservative screening for possible reviewers; even passing tracks are weak.
    Median filtering after splitting avoids interpolating across a jump/cut.
    """
    pts = np.asarray(track.get("points", []), float)
    if len(pts) < 12 or (not static and track["background"] < 0.60):
        return None
    w = track["width"]
    xy = pts[:, 1:3] if static else pts[:, 3:5]
    net = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    breaks = np.where((net > 0.035 * w) | (np.diff(pts[:, 0]) > 0.23))[0] + 1
    best, duration = None, 0
    for section in np.split(np.arange(len(pts)), breaks):
        if len(section) < 12:
            continue
        t = pts[section, 0]
        if t[-1] - t[0] < 1.2 or t[-1] - t[0] <= duration:
            continue
        z = xy[section]
        smooth = median_filter(z, (5, 1), mode="nearest")
        travel = np.linalg.norm(smooth[-1] - smooth[0])
        steps = np.linalg.norm(np.diff(smooth, axis=0), axis=1)
        noise = np.median(np.linalg.norm(z - smooth, axis=1))
        if (
            travel < max(w * 0.019, 7 * noise)
            or steps.max() > 0.22 * travel
            or steps.sum() > 3.5 * travel
        ):
            continue
        duration = float(t[-1] - t[0])
        best = (float(t[0]), float(t[-1]), relative_xy(t, smooth))
    return best


def retrack(path, source, start, roi, progress=None):
    import cv2

    from ...weld_human import follow

    stream = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, im = stream.read()
            if not ok:
                break
            frames.append((start + stream.get(cv2.CAP_PROP_POS_MSEC) * 0.001, im))
    finally:
        stream.release()
    if len(frames) < 12:
        raise ValueError("无法重新跟踪视频工作区")
    return follow(frames, source, roi, progress=progress)


def image_interval(pts, w):
    """Keep only a contiguous observed image track. No velocity or spatial metric."""
    if len(pts) < 12:
        return None
    gaps = np.diff(pts[:, 0]) > 0.23
    jumps = np.linalg.norm(np.diff(pts[:, 1:3], axis=0), axis=1) > 0.06 * w
    chunks = np.split(pts, np.flatnonzero(gaps | jumps) + 1)
    valid = [v for v in chunks if len(v) >= 12 and v[-1, 0] - v[0, 0] >= 1.2]
    return max(valid, key=lambda a: a[-1, 0] - a[0, 0]) if valid else None


def ledger(folder: Path, inventory: Path, out: Path, review=None):
    manifest = read(folder / "index.json")
    checks = read(review) if review else {}
    exclusions = checks.get("exclude", {})
    if checks:
        if checks["inventory"] != manifest["id"]:
            raise ValueError("复核清单指向其他视频版本")
        referenced = set(exclusions) | set(checks["retrack"]) | set(checks["captions"])
        if not referenced.issubset({r["id"] for r in manifest["rows"]}):
            raise ValueError("复核清单中存在未知片段")
        save(out / "screening.json", checks)
    sources = {s["id"]: s for s in read(inventory)}
    rows, previous, seen = [], {}, set()
    for clip in sorted(manifest["rows"], key=lambda x: (x["source_id"], x["start"])):
        cid, sid = key(clip["id"]), clip["source_id"]
        source = sources[sid]
        a, b = clip["start"], clip["end"]
        path = inside(folder, clip["video"])
        if (
            source["sha256"] != clip["source_sha256"]
            or source["state"] != "verified"
            or digest(path) != clip["sha256"]
            or clip["sha256"] in seen
            or clip["group"] != source["group"]
            or clip["split"] != source["split"]
            or a < previous.get(sid, 0)
            or a >= b
            or b > source["duration"] + 0.1
        ):
            raise ValueError("素材哈希、来源分组或时间范围异常 " + cid)
        previous[sid] = b
        seen.add(clip["sha256"])
        if cid in exclusions:
            continue
        cfg = checks.get("groups", {}).get(clip["group"], {})
        if cfg and (source["split"] != "unassigned" or cfg["asset"] != clip["asset"]):
            raise ValueError("补充来源不能修改原有训练或留出分组")
        track = read(folder / "tracks" / (cid + ".json"))
        region = checks.get("retrack", {}).get(cid)
        if region:
            track = retrack(path, source, a, region["roi"])
        pts = np.asarray(track["points"])
        row = {
            k: clip[k]
            for k in (
                "id",
                "source_id",
                "asset",
                "group",
                "split",
                "url",
                "license",
                "title",
                "sha256",
                "source_sha256",
                "caption",
                "observation",
                "start",
                "end",
                "reason",
                "evidence",
            )
        }
        row.update(
            kind="archive_rgb",
            process=cfg.get("process", source.get("process")),
            training=False,
            quality="review",
            scope="2D arc proxy",
            confidence=track["coverage"],
            background=track["background"],
            review=clip["review"],
        )
        row["caption"] = checks.get("captions", {}).get(cid, row["caption"])
        row["archive_split"] = clip["split"]
        row["split"] = cfg.get("text_split", clip["split"])
        row["reason"] = track["reason"]
        if region:
            row["region_review"] = region
            save(out / "retracked" / (cid + ".json"), track)
        part = None
        if cfg.get("scope") == "image_only":
            visible = image_interval(pts, track["width"])
            if visible is not None:
                row.update(
                    quality="image",
                    scope="pixel trace only",
                    reason=cfg["note"],
                    span=[float(visible[0, 0] - a), float(visible[-1, 0] - a)],
                )
                overlay = (visible[:, :3] - [a, 0, 0]) / [1, track["width"], track["height"]]
                save(out / "evidence" / (cid + ".json"), overlay.round(5).tolist())
        elif track["usable"]:
            part = pts[0, 0], pts[-1, 0], np.array(track["curve"])
            row["quality"] = "whole"
        else:
            part = stable_interval(track, source.get("static"))
            if part is not None:
                row["quality"] = "partial"
        if part is not None:
            u, v, profile = part
            visible = pts[(pts[:, 0] >= u) & (pts[:, 0] <= v), :3]
            visible = (visible - [a, 0, 0]) / [1, track["width"], track["height"]]
            row.update(
                span=[float(u - a), float(v - a)],
                mask=VISIBLE,
                profile=profile.round(5).tolist(),
                # A proxy curve has no expert-labelled condition. Keep these
                # three relative spatial regions out of the learned graph.
                features=describe(np.pad(profile, ((0, 0), (0, 3))), [0.3, 0.7], VISIBLE),
            )
            save(out / "evidence" / (cid + ".json"), visible.round(5).tolist())
        if region:
            row["reason"] = region["note"] + row["reason"]
        rows.append(row)
    counts = Counter(x["quality"] for x in rows)
    summary = {
        "version": manifest["id"],
        "sources": len(previous),
        "videos": len(sources),
        "segments": len(rows),
        "seconds": round(sum(r["end"] - r["start"] for r in rows), 2),
        "whole": counts["whole"],
        "partial": counts["partial"],
        "pending": counts["review"],
        "image": counts["image"],
        "excluded": exclusions,
        "screened": checks.get("version"),
        "indexed": len(manifest["rows"]),
        "included_sources": len({r["source_id"] for r in rows}),
        "paired": 0,
        "reasons": dict(Counter(r["reason"] for r in rows)),
    }
    for group in {r["group"] for r in rows}:
        if len({r["split"] for r in rows if r["group"] == group}) != 1:
            raise ValueError("图文补充导致同一来源跨集合")
    save(out / "ledger.jsonl", rows, lines=True)
    save(out / "summary.json", summary)
    return summary


def prepare_text(folder, archive):
    """Sample preselected human intervals for auxiliary descriptive SFT only."""
    import cv2

    from ..files import load_rows

    (archive / "images").mkdir(exist_ok=True)
    rows = []
    for row in load_rows(archive / "ledger.jsonl"):
        if row["split"] not in ("train", "val") or not row["caption"].strip():
            continue
        video = folder / "videos" / (key(row["id"]) + ".mp4")
        if digest(video) != row["sha256"]:
            raise ValueError("待描述视频与清单不符")
        cap = cv2.VideoCapture(str(video))
        frames = []
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for idx in (0.16, 0.5, 0.84):
                cap.set(cv2.CAP_PROP_POS_FRAMES, round(total * idx))
                ok, image = cap.read()
                if not ok:
                    raise ValueError("缺失图文样本 " + row["id"])
                h, w = image.shape[:2]
                ratio = min(128 / h, 96 / w)
                tile = np.zeros((128, 96, 3), np.uint8)
                small = cv2.resize(
                    image, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_AREA
                )
                sh, sw = small.shape[:2]
                y, x = (128 - sh) // 2, (96 - sw) // 2
                tile[y : y + sh, x : x + sw] = small
                frames.append(tile)
        finally:
            cap.release()
        image = "images/" + row["id"] + ".png"
        (archive / image).write_bytes(cv2.imencode(".png", np.hstack(frames))[1].tobytes())
        rows.append(
            {
                **{k: row[k] for k in ("id", "kind", "split", "caption", "group", "sha256")},
                "image": image,
                "image_hash": digest(archive / image),
                "scope": "weak-caption-only",
            }
        )
    save(archive / "text.jsonl", rows, lines=True)
    return dict(Counter(r["split"] for r in rows))
