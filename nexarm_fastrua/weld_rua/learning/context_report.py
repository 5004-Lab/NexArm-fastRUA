"""Recompute metrics from unwarped XY coordinates for every protocol and source."""

import argparse
import csv
import zipfile
from pathlib import Path

import numpy as np

from ..files import digest, read, save
from .context_memory import CUTS, load
from .context_study import GROUPS
from .episode_detail import calibrate, details
from .episode_trend import calibrate_trend, progress
from .retrieval_policy import SEEDS
from .state_retrieval import metrics
from .teaching_report import paired

HORIZONS = (32, 4, 1)


def naive(xy, h, velocity=False):
    a = np.asarray(xy)[31:63:h]
    d = a - np.asarray(xy)[30:62:h] if velocity else np.zeros_like(a)
    return (a[:, None] + np.arange(1, h + 1)[None, :, None] * d[:, None, :]).reshape(
        32, 2
    )


def score(row, pred, h):
    xy = np.asarray(row["xy"])
    p = np.asarray(pred)
    vals = metrics(row, p)
    # Predicted path in the plotted plane, with the same boundary as the reference.
    dv = np.diff(xy[31:], axis=0)
    dp = np.diff(np.vstack([xy[31], p]), axis=0)
    norm = lambda v: np.linalg.norm(v, axis=-1)
    vals["length"] = float(norm(dp).sum() / max(1e-10, norm(dv).sum()))
    radius = norm(p - xy[31]).max()
    radius_ref = norm(xy[32:] - xy[31]).max()
    vals["radius"] = float(abs(radius - radius_ref))
    vals["reach"] = float(radius / max(1e-10, radius_ref))
    vals["shape"] = abs(vals["length"] - 1)
    vals["velocity"] = float(norm(dp - dv).mean())
    vals["p95"] = float(np.percentile(norm(p - xy[32:]), 95))
    # Do not give credit for movement caused solely by observing the previous point.
    delta = p[::h] - xy[31:63:h]
    actual = dv[::h]
    vals["stepError"] = float(norm(delta - actual).mean())
    vals["directionLoss"] = 1 - float(
        (
            (delta * actual).sum(-1) / np.maximum(norm(delta) * norm(actual), 1e-12)
        ).mean()
    )
    return vals


def history(live, rows):
    old = live / "policy-runs/WLD-VLA-1797177770"
    doc = read(old / "predictions-8.json")
    if doc["corpus"] != "WLD-AGENT-1797177770":
        raise ValueError("Pilot mismatch")
    lookup = {v["code"]: v["pred"] for v in doc["rows"]}
    return [(42, [lookup[r["code"]] for r in rows])]


def study(live, folder, out):
    groups, hmm, visual, _ = load(live, folder)
    entries = read(folder / "locked.json")
    if entries["memory"] != digest(folder / "memory.json") or {
        (r["seed"], r["arm"]) for r in entries["runs"]
    } != {(s, a) for s in SEEDS for a in GROUPS}:
        raise ValueError("Run mismatch")
    summary = {
        "schema": "context-v2",
        "gpu": entries["gpu"],
        "seeds": list(SEEDS),
        "lock": digest(folder / "locked.json"),
        "groups": {
            k: [len(v), len({r["sha256"] for r in v})] for k, v in groups.items()
        },
        "folds": {},
    }
    train = groups["train"]
    gain = calibrate(folder, train, groups["validation"], out)
    alpha = calibrate_trend(folder, train, groups["validation"], visual, hmm, out)
    for split in ("legacy", "test", "validation"):
        rows = groups[split]
        refs = [
            {
                **{
                    k: r[k] for k in ("code", "video", "xy", "times", "width", "height")
                },
                "source": r["sha256"],
                "actual": r.get("actual", r["times"]),
                "stabilized": r.get("stabilized", False),
            }
            for r in rows
        ]
        proposal, displaced, selected = progress(train, rows, visual, hmm)
        for row, hit in zip(refs, selected, strict=True):
            row["trend"] = hit
        old = history(live, rows) if split == "legacy" else None
        raw = {
            a: [(s, np.load(folder / split / f"{a}-{s}.npz")) for s in SEEDS]
            for a in GROUPS
        }
        results = {
            "alpha": alpha,
            "gain": gain,
            "references": refs,
            "examples": {},
            "scores": {},
            "paired": {},
        }
        allrows = []
        for h in HORIZONS:
            records = []
            arms = {a: [(s, arr[str(h)]) for s, arr in vals] for a, vals in raw.items()}
            arms.update(
                {
                    k: [(0, [naive(r["xy"], h, k == "velocity") for r in rows])]
                    for k in ["hold", "velocity"]
                }
            )
            arms["uncalibrated"] = [(s, a["raw" + str(h)]) for s, a in raw["real"]]
            if h == 32:
                arms.update(details(raw["real"], train, rows, gain))
                for name in ["trend", "crossed", "multiscale"]:
                    arms[name] = []
                    for j, (seed, paths) in enumerate(arms["real"]):
                        guide = displaced[j] if name == "crossed" else proposal
                        y = paths + alpha * (guide - paths)
                        if name == "multiscale":
                            y = y + (arms["detail"][j][1] - paths)
                        arms[name].append((seed, y))
            if h == 32 and old:
                arms["previous"] = old
            for arm, values in arms.items():
                for seed, ys in values:
                    sr = []
                    for r, y in zip(rows, ys, strict=True):
                        obj = score(r, y, h)
                        sr.append({"metrics": obj})
                        allrows.append(
                            {
                                "code": r["code"],
                                "source": r["sha256"],
                                "h": h,
                                "arm": arm,
                                "seed": seed,
                                **obj,
                            }
                        )
                    records.append({"arm": arm, "seed": seed, "rows": sr})
                    if seed in (42, 0):
                        results["examples"].setdefault(str(h), {})[arm] = (
                            np.asarray(ys).round(8).tolist()
                        )
            stats = {}
            for arm in arms:
                m = [v for v in records if v["arm"] == arm]
                stats[arm] = {
                    k: float(np.mean([s["metrics"][k] for v in m for s in v["rows"]]))
                    for k in m[0]["rows"][0]["metrics"]
                }
            results["scores"][str(h)] = stats
            results["paired"][str(h)] = paired(
                records,
                refs,
                ("shuffled", "none", "hold", "velocity", "motion", "uncalibrated"),
            )
            if h == 32:
                results["trendPairs"] = paired(
                    [
                        {
                            **run,
                            "arm": "real"
                            if run["arm"] == "trend"
                            else "local"
                            if run["arm"] == "real"
                            else run["arm"],
                        }
                        for run in records
                    ],
                    refs,
                    ("local", "crossed", "none", "hold"),
                )
                results["detailPairs"] = paired(
                    [
                        {
                            **run,
                            "arm": "real"
                            if run["arm"] == "detail"
                            else "mean"
                            if run["arm"] == "real"
                            else run["arm"],
                        }
                        for run in records
                    ],
                    refs,
                    ("mean", "scrambled", "none"),
                )
            print(
                split,
                h,
                [
                    (
                        a,
                        round(x["ade"], 5),
                        round(x["length"], 3),
                        round(1 - x["directionLoss"], 3),
                    )
                    for a, x in stats.items()
                ],
            )
        example = dict(raw["real"])[42]
        for i, r in enumerate(refs):
            r["matches"] = []
            for j, idx in enumerate(example["donor"][i]):
                win, k = divmod(int(idx), len(CUTS))
                donor = train[win]
                if donor["sha256"] == r["source"]:
                    raise ValueError("Self retrieval")
                r["matches"].append(
                    {
                        "code": donor["code"],
                        "time": donor["times"][CUTS[k] - 1],
                        "gain": float(example["gain"][i, j]),
                        "weight": float(example["weights"][i, j]),
                        "gate": example["gates"][i, j].tolist(),
                        "distance": example["evidence"][i, j].tolist(),
                    }
                )
        save(out / f"{split}.json", results)
        with (out / f"{split}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            table = csv.DictWriter(f, fieldnames=list(allrows[0]))
            table.writeheader()
            table.writerows(allrows)
        summary["folds"][split] = {k: results[k] for k in ["scores", "paired"]}
    save(out / "summary.json", summary)
    with zipfile.ZipFile(
        out / "context-study.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as bundle:
        for p in [
            Path(__file__).with_name("episode_detail.py"),
            Path(__file__).with_name("episode_trend.py"),
            out / "trend.json",
            out / "calibration.json",
            folder / "locked.json",
            folder / "memory.json",
            out / "summary.json",
            *folder.glob("*.pt"),
            *folder.glob("*/*.npz"),
            *out.glob("*.csv"),
            *Path(__file__).parent.glob("context_*.py"),
        ]:
            bundle.write(
                p, p.parent.name + "/" + p.name if p.suffix == ".npz" else p.name
            )
        for fold in summary["folds"]:
            bundle.write(out / f"{fold}.json", f"{fold}.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ["live", "folder", "output"]:
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    study(args.live, args.folder, args.output)
