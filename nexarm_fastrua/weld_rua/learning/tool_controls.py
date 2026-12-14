"""Common-start controls on the same non-anchor frames; no training or model selection."""

import argparse
import json
from pathlib import Path

import numpy as np

from .tool_evidence import checked_video, publish
from .tool_grounding import KEYS


def compare(row, predict):
    frames = row["frames"]
    good = [i for i, d in enumerate(frames) if d.get("tip") is not None]
    if not good:
        return
    start = good[0]
    baseline = predict(start, frames[start]["tip"])
    for i, d in enumerate(frames[start:], start):
        if "tip" in d:
            d["raft"] = baseline[i - start]
        if "probe" not in d:
            continue
        t = np.array(d["probe"])
        j = max(z for z in KEYS if z < i)
        k = min(z for z in KEYS if z > i)
        a, b = frames[j], frames[k]
        s = (d["time"] - a["time"]) / (b["time"] - a["time"])
        p = (1 - s) * np.array(a["seed"]) + s * np.array(b["seed"])
        d["linear"] = p
        d["linearErr"] = np.linalg.norm(p - t)
        d["raftErr"] = np.linalg.norm(d["raft"] - t)
    row["commonStart"] = start


def main(graph, ledger, out, models):
    from ..experience.agent import FLOW, track, tracker
    from ..studio.records import Records
    from .observation_audit import frames

    rec = Records()
    hashes = {}
    rows = json.loads((ledger / "evidence.json").read_text(encoding="utf8"))
    refs = {r["code"]: r for r in json.loads(graph.read_text(encoding="utf8"))["rows"]}
    net = tracker(models / FLOW)
    for row in rows:
        if not any("tip" in d for d in row["frames"]):
            continue
        ref = refs[row["code"]]
        if row["sha256"] != ref["sha256"] or [d["time"] for d in row["frames"]] != [
            round(t, 7) for t in ref["times"]
        ]:
            raise ValueError(row["code"])
        imgs = frames(checked_video(rec, row, hashes), ref)
        wh = np.array(imgs[0].size)

        def predict(i, p, imgs=imgs, wh=wh):
            x, y = np.array(p) * 1000 / wh
            return track(net, imgs[i:], {"x": float(x), "y": float(y)}) * wh

        compare(row, predict)
    publish(rows, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("graph", "ledger", "out", "models"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    main(a.graph, a.ledger, a.out, a.models)
