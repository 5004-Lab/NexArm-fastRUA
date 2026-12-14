"""Audit matched models, compute source-paired gains and publish stage timing evidence."""

import argparse
import csv
import io
import time
import zipfile
from pathlib import Path

import numpy as np

from ..files import digest, read, save
from .stage_memory import StageMemory, trace
from .state_retrieval import metrics, prefix
from .teaching_report import checked_evaluation, paired

CONTRASTS = ("shuffled", "none", "noState", "previous")
CHANNELS = ("pathOnly", "guideOnly", "stateOnly", "muteState", "masked", "raw")


def timing(ref, state):
    dt = np.diff(ref["times"][31:])
    labels = np.asarray(ref["state"])
    state = np.asarray(state)
    mat = np.zeros((3, 3))
    np.add.at(mat, (labels, state), dt / dt.sum())
    return mat.tolist()


def prior_correction(root, fold, data, extra):
    """Keep post-hoc contrasts separate from the primary comparison."""
    path = root / (fold + "-calibration.json")
    if not path.is_file():
        return
    correction = read(path)
    if (
        correction["fullLock"] != data["fullLock"]
        or correction["partition"] != fold
        or correction["implementation"]
        != digest(Path(__file__).with_name("stage_calibration.py"))
    ):
        raise ValueError("Calibration record mismatch")
    refs = data["references"]
    summary = {}
    for new, old in zip(correction["runs"], data["runs"] + extra["runs"], strict=True):
        if any(new[k] != old[k] for k in ("group", "arm", "seed", "checkpoint")):
            raise ValueError("Unpaired calibrated control")
        arm = "noState" if new["group"] == "no_state" else old["arm"]
        for ref, x, y in zip(refs, new["rows"], old["rows"], strict=True):
            if ref["code"] != x["code"] or not np.allclose(
                np.sum(x["prob"], axis=1), 1
            ):
                raise ValueError("Invalid stage probabilities")
            summary.setdefault(arm, []).append((ref["source"], x, y))
    correction_info = {"counts": correction["counts"], "sha256": digest(path)}
    for unit in ("source", "window"):
        scores = {}
        for arm, values in summary.items():
            ids = [s for s, _, _ in values]
            _, inv, n = np.unique(ids, return_inverse=True, return_counts=True)
            w = (1 / n[inv]) if unit == "source" else np.ones(len(ids))
            w = w / w.sum()
            row = {}
            for name, j in (("before", 2), ("after", 1)):
                group = [v[j] for v in values]
                result = {
                    k: float(w @ [r["metrics"][k] for r in group])
                    for k in group[0]["metrics"]
                }
                for field in ("headConfusion", "confusion"):
                    mat = np.einsum(
                        "n,nij->ij",
                        w,
                        [(r if j == 1 else r["stage"])[field] for r in group],
                    )
                    result[field] = mat.tolist()
                    result[field + "F1"] = float(
                        (
                            2
                            * mat.diagonal()
                            / np.maximum(1e-12, mat.sum(0) + mat.sum(1))
                        ).mean()
                    )
                row[name] = result
            scores[arm] = row
        correction_info[unit] = scores
    data["balance"] = correction_info


def enrich(source, phase, root, fold):
    corpus = source / "corpus"
    data = checked_evaluation(root, fold, corpus)
    prev = checked_evaluation(phase, fold, corpus)
    extra = read(root / "no_state" / (fold + "-evaluation.json"))
    lock = read(root / "locked.json")
    refs = data["references"]
    if (
        extra["freeze"] != digest(root / "no_state/locked.json")
        or extra["fullLock"] != data["fullLock"]
        or data["fullLock"] != digest(root / "locked.json")
        or prev["fullLock"] != data["pilot"]
        or data["pilot"] != digest(phase / "locked.json")
        or extra["references"] != refs
        or extra["partition"] != fold
        or any(data[k] != prev[k] for k in ["seeds", "graph", "base", "prior"])
        or [{k: v for k, v in r.items() if k not in ("speed", "state")} for r in refs]
        != prev["references"]
    ):
        raise ValueError("Mismatched partitions or controls")
    for name, sha in lock["code"].items():
        if digest(Path(__file__).with_name(name + ".py")) != sha:
            raise ValueError("Stage implementation changed")
    graph = read(corpus / "graph.json")
    if digest(corpus / "prior.json") != data["prior"]:
        raise ValueError("Prior changed")
    train = [r for r in graph["rows"] if r["split"] == "train"]
    records = {r["code"]: r for r in graph["rows"] if r["split"] == fold}
    bank = StageMemory(train, read(corpus / "prior.json"), graph["kinetic"])
    fractions = []
    for r in train:
        state, _ = trace(r, r["xy"][32:])
        dt = np.diff(r["times"][31:])
        fractions.append(dt[state == 2].sum() / dt.sum())
    data["trainMedian"] = float(np.median(fractions))
    for ref in refs:
        dt = np.diff(ref["times"][31:])
        ref["constantSeconds"] = float(data["trainMedian"] * dt.sum())
    frozen = {(r["group"], r["arm"], r["seed"]): r for r in lock["runs"]}
    controls = {r["seed"]: r for r in extra["runs"]}
    earlier = {(r["arm"], r["seed"]): r for r in prev["runs"]}
    if (
        len(frozen) != 4 * len(data["seeds"])
        or set(controls) != set(data["seeds"])
        or len(extra["runs"]) != len(controls)
    ):
        raise ValueError("Missing control runs")
    for run in data["runs"] + extra["runs"]:
        group, arm, seed = run["group"], run["arm"], run["seed"]
        if (
            any(run[k] != v for k, v in frozen[group, arm, seed].items())
            or digest(root / group / f"{arm}-{seed}.pt") != run["checkpoint"]
        ):
            raise ValueError("Wrong weights")
        for row, ref, old in zip(
            run["rows"], refs, earlier[arm, seed]["rows"], strict=True
        ):
            r = records[ref["code"]]
            aux = row["stage"]
            if (
                row["code"] != r["code"]
                or row["retrieved"] != old["retrieved"]
                or row["metrics"] != metrics(r, row["pred"])
                or aux["state"] != trace(r, row["pred"])[0].tolist()
                or not np.allclose(np.sum(aux["prob"], axis=1), 1)
            ):
                raise ValueError("Unmatched window, route or score")
            if group == "no_state" or arm == "none":
                if np.any(aux["prior"]):
                    raise ValueError("Graph-state ablation leaked")
            else:
                replay = bank.query(prefix(r), arm, seed)
                if replay["trace"] != row["retrieved"] or not np.allclose(
                    replay["guide"][:, -12:], aux["prior"]
                ):
                    raise ValueError("Stage replay mismatch")
            aux["confusion"] = timing(ref, aux["state"])
            aux["headConfusion"] = timing(ref, np.argmax(aux["prob"], axis=1))
            # Save only the three time-local empirical class weights used in figures.
            aux["prior"] = [v[8:11] for v in aux["prior"]]
            row["previous"] = old["metrics"]
    additional = []
    for run in data["runs"]:
        if run["arm"] != "real":
            continue
        seed = run["seed"]
        other = controls[seed]
        for row, off in zip(run["rows"], other["rows"], strict=True):
            row["noState"] = off["metrics"]
            row["stage"]["offSpeed"] = off["stage"]["speed"]
            row["stage"]["offState"] = off["stage"]["state"]
            row["stage"]["offFraction"] = off["stage"]["fraction"]
        additional.append(dict(other, arm="noState"))
        additional.append(dict(earlier["real", seed], arm="previous"))
    data["paired"] = paired(data["runs"] + additional, refs, CONTRASTS)
    data["stageRuns"] = [
        {k: v for k, v in r.items() if k != "rows"} for r in extra["runs"]
    ]
    prior_correction(root, fold, data, extra)
    return data


def write_csv(archive, fold, data):
    buf = io.StringIO()
    writer = csv.writer(buf)
    keys = list(data["paired"])
    fields = ("metrics", "previous", "noState", *CHANNELS)
    writer.writerow(
        [
            "arm",
            "seed",
            "code",
            "source_sha256",
            "target_s",
            "pred_s",
            "head_fraction",
            "train_median_s",
            *[f + "_" + k for f in fields for k in keys],
        ]
    )
    for run in data["runs"]:
        for ref, r in zip(data["references"], run["rows"], strict=True):
            writer.writerow(
                [
                    run["arm"],
                    run["seed"],
                    r["code"],
                    ref["source"],
                    ref["style"]["dwell"],
                    r["style"]["dwell"],
                    r["stage"]["fraction"],
                    ref["constantSeconds"],
                    *[r.get(f, {}).get(k, "") for f in fields for k in keys],
                ]
            )
    archive.writestr(fold + ".csv", buf.getvalue())
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["metric", "control", "control_minus_real", "ci025", "ci975", "wins", "sources"]
    )
    for key, bands in data["paired"].items():
        for arm, b in bands.items():
            writer.writerow([key, arm, b["delta"], b["lo"], b["hi"], b["wins"], b["n"]])
    archive.writestr(fold + "-paired.csv", buf.getvalue())


def bundle(root, out):
    name = out / "Weld-RUA-stage-study.zip"
    tmp = name.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(root / "locked.json", "locked.json")
        for fold in ["validation", "test"]:
            path = out / (fold + ".json")
            z.write(path, path.name)
            info = read(path)
            write_csv(z, fold, info)
            if "balance" in info:
                calibration = root / (fold + "-calibration.json")
                if digest(calibration) != info["balance"]["sha256"]:
                    raise ValueError("Calibration archive mismatch")
                z.write(calibration, calibration.name)
        guide = Path(__file__).parents[1] / "STAGE.md"
        if guide.is_file():
            z.write(guide, "README.md")
    tmp.replace(name)
    return digest(name)


def publish(source, phase, root, out, watch):
    done = []
    while True:
        runs = []
        if (root / "fitting.json").exists():
            for r in read(root / "fitting.json")["runs"]:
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
                if r["group"] == "no_state":
                    item["arm"] = "noState"
                runs.append(item)
        current = None
        for group in ("study", "no_state"):
            path = root / group / "progress.json"
            if path.is_file():
                current = read(path)
                if group == "no_state":
                    current["arm"] = "noState"
        for fold in ("validation", "test"):
            if (
                fold not in done
                and (root / "no_state" / (fold + "-evaluation.json")).exists()
            ):
                save(out / (fold + ".json"), enrich(source, phase, root, fold))
                print("verified", fold, flush=True)
                done.append(fold)
        archive = bundle(root, out) if len(done) == 2 else None
        save(
            out / "index.json",
            {
                "runs": runs,
                "completed": done,
                "archive": archive,
                "current": current,
                "updated": time.time(),
            },
        )
        if not watch or len(done) == 2:
            break
        time.sleep(8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ["source", "phase", "root", "out"]:
        parser.add_argument(arg, type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    publish(args.source, args.phase, args.root, args.out, args.watch)
