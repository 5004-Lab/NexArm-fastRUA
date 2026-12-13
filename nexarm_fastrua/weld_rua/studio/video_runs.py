"""Read only complete snapshots published by the local Fast-RUA worker."""
import os
from ..files import key, read, digest


def progress(folder):
    d = read(folder / "progress.json")
    d.setdefault("fusion", "prefix")
    pid = d.pop("pid", None)
    if d["status"] == "running" and pid and os.name == "posix":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            d.update(status="error", stage="failed", error="训练进程已离线")
    return d


def get(rec, uid="", part="state"):
    root = rec.work / "video-runs"
    latest = root / "latest.json"
    if not latest.is_file():
        return None
    run_id = key(uid or read(latest)["id"])
    if not run_id.startswith("WLD-VIDEO-"):
        raise ValueError("未知视频训练记录")
    folder = root / run_id
    d = progress(folder)
    if part == "state":
        # Older runs carry derived comparisons alongside the recorded metrics.
        for row in [*d.get("history", []), d.get("best")]:
            if row:
                row.pop("sensitivity", None)
        d["runs"] = [
            p.parent.name
            for p in sorted(root.glob("WLD-VIDEO-*/progress.json"), reverse=True)
        ]
        replay = folder / "replay.json"
        if replay.is_file():
            verified = read(replay)
            if verified["id"] == run_id and verified["epoch"] == d["best"]["epoch"]:
                d["replay"] = verified
        d["has_graph"] = bool(d.get("graph_sha256"))
        return d
    if part not in ("graph", "predictions"):
        raise ValueError("未知训练数据")
    path = folder / (part + ".json")
    if not path.exists():
        return None
    data = read(path)
    if data["version"] != d["version"] or (
        part == "predictions" and data["prior"] != d["prior_sha256"]
    ):
        raise ValueError("训练记录与数据版本不符")
    if part == "predictions":
        for row in data["rows"]:
            row.pop("sensitivity", None)
    return data


def frame(rec, uid, sample):
    """Only serve a frame if it is listed in the run's sample manifest."""
    run_id = key(uid)
    if not run_id.startswith("WLD-VIDEO-"):
        raise ValueError("未知训练记录")
    folder = rec.work / "video-runs" / run_id
    sample = key(sample)
    item = next((r for r in read(folder / "tracks.json") if r["id"] == sample), None)
    path = folder / "frames" / (sample + ".jpg")
    if not item or digest(path) != item["frame_sha256"]:
        raise FileNotFoundError
    return path
