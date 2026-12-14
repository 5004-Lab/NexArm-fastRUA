"""Export a source-auditable report for the 5090 study viewer."""

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np

from ..files import digest, read, save
from .state_retrieval import ARMS


def paired(runs, refs, controls=("shuffled", "none")):
    # Pair per original first, e.g. runs, windows and seeds are not independent
    # draws from the population of videos.
    videos = sorted({r["source"] for r in refs})
    mask = np.array([[r["source"] == s for r in refs] for s in videos], float)
    mask /= mask.sum(axis=1, keepdims=True)
    draws = np.random.default_rng(3921).integers(0, len(videos), (5000, len(videos)))
    result = {}
    for metric in runs[0]["rows"][0]["metrics"]:
        means = {}
        for arm in ("real", *controls):
            values = np.array(
                [
                    [q["metrics"][metric] for q in v["rows"]]
                    for v in runs
                    if v["arm"] == arm
                ]
            )
            means[arm] = mask @ values.mean(0)
        result[metric] = {}
        for arm in controls:
            gains = means[arm] - means["real"]
            low, high = np.percentile(gains[draws].mean(axis=1), [2.5, 97.5])
            result[metric][arm] = {
                "delta": float(gains.mean()),
                "lo": float(low),
                "hi": float(high),
                "wins": int((gains > 1e-12).sum()),
                "n": len(videos),
            }
    return result


def checked_evaluation(root, fold, corpus):
    data = read(root / "study" / (fold + "-evaluation.json"))
    lock = read(root / "study/locked.json")
    if (
        data["freeze"] != digest(root / "study/locked.json")
        or data["partition"] != fold
        or data["graph"] != digest(corpus / "graph.json")
    ):
        raise ValueError("Study lock mismatch")
    refs = data["references"]
    graph = read(corpus / "graph.json")
    if [r["code"] for r in refs] != [
        r["code"] for r in graph["rows"] if r["split"] == fold
    ]:
        raise ValueError("Wrong evaluation split")
    train = {r["code"]: r["sha256"] for r in graph["rows"] if r["split"] == "train"}
    if set(train.values()) & {r["source"] for r in refs}:
        raise ValueError("Source overlap")
    if {(v["arm"], v["seed"]) for v in data["runs"]} != {
        (a, s) for a in ARMS for s in data["seeds"]
    }:
        raise ValueError("Missing condition")
    for run, saved in zip(data["runs"], lock["runs"], strict=True):
        if any(run[k] != val for k, val in saved.items()):
            raise ValueError("Wrong checkpoint")
        for r, ref in zip(run["rows"], refs, strict=True):
            if ref["code"] != r["code"]:
                raise ValueError("Bad pairing")
            for item in r["retrieved"]:
                a, b = item["key"], item["path"]
                if a not in train or b not in train:
                    raise ValueError("Non-train path")
                if (
                    run["arm"] == "real"
                    and a != b
                    or run["arm"] == "shuffled"
                    and (train[a] == train[b] or run["assignment"][a] != b)
                ):
                    raise ValueError("Incorrect routing")
    return data


def report(root, out, fold):
    data = checked_evaluation(root, fold, root / "corpus")
    data["paired"] = paired(data["runs"], data["references"])
    save(out / (fold + ".json"), data)


def distribute(corpus, out):
    rows = read(corpus / "graph.json")["rows"]
    ledger = read(corpus / "sources.json")
    prior = read(corpus / "prior.json")
    if {a["code"] for a in prior["edges"]} != {
        r["code"] for r in rows if r["split"] == "train"
    }:
        raise ValueError("Graph includes non-training windows")
    save(out / "prior.json", prior)
    save(out / "sources.json", ledger)
    windows = []
    for r in rows:
        w = {
            k: r[k]
            for k in (
                "code",
                "mode",
                "profile",
                "times",
                "xy",
                "video",
                "split",
                "support",
                "coverage",
                "noise",
                "quality",
                "evidence",
                "cue",
                "observations",
                "concept",
                "frame_time",
            )
        }
        windows.append(w)
    save(out / "windows.json", windows)


def publish(work, root, out, watch):
    out.mkdir(parents=True, exist_ok=True)
    total = len(read(work / "teaching/index.json")["clips"])
    old = read(work / "agent-runs/WLD-AGENT-1797177770/graph.json")
    past = [r["motion"]["signatures"] for r in old["rows"] if r["split"] == "train"]
    if len(past) != 19:
        raise ValueError("Unexpected pilot version")
    study = root / "study"
    distributed = False
    completed = set()
    while True:
        files = list((root / "candidates").glob("*.json"))
        rows = [read(f) for f in files]
        progress = {
            "total": total,
            "scanned": len(list((root / "tracks").glob("*.json"))),
            "screened": sum(x["status"] != "error" for x in rows),
            "candidates": sum(len(x["rows"]) for x in rows),
            "eligible": sum(bool(x["rows"]) for x in rows),
            "frames": sum(x["frames"] for x in rows),
            "legacy": past,
            "updated": time.time(),
            "modes": dict(Counter(r["mode"] for x in rows for r in x["rows"])),
            "rhythms": dict(
                Counter(r["profile"]["rhythm"] for x in rows for r in x["rows"])
            ),
        }
        if not distributed and (root / "corpus/graph.json").exists():
            distribute(root / "corpus", out)
            distributed = True
        progress["graphReady"] = distributed
        progress["frozen"] = (root / "frozen.pt").exists()
        if (study / "progress.json").exists():
            progress["current"] = read(study / "progress.json")
        if (study / "fitting.json").exists():
            progress["runs"] = [
                {
                    k: v[k]
                    for k in [
                        "arm",
                        "seed",
                        "epoch",
                        "losses",
                        "validationLoss",
                        "seconds",
                    ]
                }
                for v in read(study / "fitting.json")["runs"]
            ]
        for fold in ["validation", "test"]:
            if fold not in completed and (study / (fold + "-evaluation.json")).exists():
                report(root, out, fold)
                completed.add(fold)
        progress["completed"] = sorted(completed)
        save(out / "index.json", progress)
        if len(completed) == 2 or not watch:
            break
        time.sleep(16)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--watch", action="store_true")
    a = cli.parse_args()
    publish(a.work, a.root, a.dest, a.watch)
