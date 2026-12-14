"""Audit each rotation ablation, replay input guides and publish the paired study."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..files import digest, read, save
from .phase_memory import PhaseMemory
from .state_retrieval import prefix
from .teaching_report import checked_evaluation, paired


def replay_guides(bank, row, record, seed, enabled):
    bank.aligned = enabled
    output = bank.query(prefix(row), "real", seed)
    if output["trace"] != record["retrieved"]:
        raise ValueError("Reference replay mismatch")
    return (100 * output["frame"]["scale"] * output["guide"][:, 1]).tolist()


def report(source, root, out, fold):
    corpus = source / "corpus"
    main = checked_evaluation(root, fold, corpus)
    old = checked_evaluation(source, fold, corpus)
    other = root / "no_rotation"
    control = read(other / (fold + "-evaluation.json"))
    full = read(root / "locked.json")
    if (
        control["partition"] != fold
        or control["freeze"] != digest(other / "locked.json")
        or main["fullLock"] != digest(root / "locked.json")
        or control["fullLock"] != main["fullLock"]
        or old["freeze"] != main["pilot"]
        or control["references"] != main["references"]
        or old["references"] != main["references"]
        or main["graph"] != old["graph"]
        or old["base"] != main["base"]
        or old["prior"] != main["prior"]
        or len(full["runs"]) != 4 * len(main["seeds"])
    ):
        raise ValueError("Different observations or source locks")
    for file, sha in full["code"].items():
        if digest(Path(__file__).with_name(file + ".py")) != sha:
            raise ValueError("Implementation changed")
    graph = read(corpus / "graph.json")
    if digest(corpus / "prior.json") != main["prior"]:
        raise ValueError("Prior changed")
    records = {r["code"]: r for r in graph["rows"] if r["split"] == fold}
    train = [r for r in graph["rows"] if r["split"] == "train"]
    bank = PhaseMemory(train, read(corpus / "prior.json"), graph["kinetic"])
    rotation = {v["seed"]: v for v in control["runs"]}
    before = {v["seed"]: v for v in old["runs"] if v["arm"] == "real"}
    indexed = {(v["group"], v["arm"], v["seed"]): v for v in full["runs"]}
    if set(rotation) != set(main["seeds"]) or set(before) != set(rotation):
        raise ValueError("Missing control")
    for run in main["runs"] + control["runs"]:
        expected = indexed[run["group"], run["arm"], run["seed"]]
        if (
            any(run[k] != v for k, v in expected.items())
            or digest(root / run["group"] / f"{run['arm']}-{run['seed']}.pt")
            != run["checkpoint"]
        ):
            raise ValueError("Checkpoint differs from frozen study")
    extras = []
    for run in main["runs"]:
        if run["arm"] != "real":
            continue
        seed = run["seed"]
        ablation = rotation[seed]
        if ablation["arm"] != "real" or ablation["group"] != "no_rotation":
            raise ValueError("Unexpected control")
        for a, b, c in zip(
            run["rows"], ablation["rows"], before[seed]["rows"], strict=True
        ):
            if not a["code"] == b["code"] == c["code"]:
                raise ValueError("Unmatched window")
            for u, v, w in zip(
                a["retrieved"], b["retrieved"], c["retrieved"], strict=True
            ):
                if any(u[k] != v[k] or u[k] != w[k] for k in ("path", "key", "weight")):
                    raise ValueError("Donor change")
                if v["phase"]["shiftRad"] != 0:
                    raise ValueError("Rotation control failed")
            a["noRotation"] = b["metrics"]
            a["previous"] = c["metrics"]
            a["comparison"] = {
                "guide": replay_guides(bank, records[a["code"]], a, seed, True),
                "original": replay_guides(bank, records[a["code"]], b, seed, False),
                "without": b["style"],
                "prior": c["style"],
                "pred": b["pred"],
            }
        extras.extend(
            [dict(ablation, arm="noRotation"), dict(before[seed], arm="previous")]
        )
    main["paired"] = paired(
        main["runs"] + extras,
        main["references"],
        ("shuffled", "none", "noRotation", "previous"),
    )
    main["rotationRuns"] = [
        {k: v for k, v in r.items() if k != "rows"} for r in control["runs"]
    ]
    main["coverage"] = sum(
        any(t["phase"]["gain"] > 0 for t in r["retrieved"])
        for r in next(x for x in main["runs"] if x["arm"] == "real")["rows"]
    )
    main["maxGuideChange"] = float(
        max(
            np.max(
                np.abs(
                    np.subtract(r["comparison"]["guide"], r["comparison"]["original"])
                )
            )
            for run in main["runs"]
            if run["arm"] == "real"
            for r in run["rows"]
        )
    )
    save(out / (fold + ".json"), main)


def publish(source, root, out, watch):
    done = []
    while True:
        fitting = (
            read(root / "fitting.json")
            if (root / "fitting.json").exists()
            else {"runs": []}
        )
        runs = []
        for r in fitting["runs"]:
            item = {
                k: r[k]
                for k in [
                    "arm",
                    "seed",
                    "epoch",
                    "losses",
                    "validationLoss",
                    "seconds",
                    "checkpoint",
                ]
            }
            if r["group"] == "no_rotation":
                item["arm"] = "noRotation"
            runs.append(item)
        latest = {}
        for group in ("study", "no_rotation"):
            path = root / group / "progress.json"
            if path.exists():
                latest = read(path)
                if group == "no_rotation":
                    latest["arm"] = "noRotation"
        for fold in ["validation", "test"]:
            if (
                fold not in done
                and (root / "no_rotation" / (fold + "-evaluation.json")).exists()
            ):
                report(source, root, out, fold)
                done.append(fold)
        archive = out / "Weld-RUA-phase-study.zip"
        save(
            out / "index.json",
            {
                "current": latest or None,
                "runs": runs,
                "completed": done,
                "archive": digest(archive)
                if len(done) == 2 and archive.is_file()
                else None,
                "updated": time.time(),
            },
        )
        if len(done) == 2 or not watch:
            break
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    publish(args.source, args.root, args.dest, args.watch)
