"""Evaluate identical windows. Optical consistency diagnostics never change any score."""

import argparse
import csv
import zipfile
from pathlib import Path

import numpy as np

from ..files import digest, read, save
from .audit_memory import calibrate, variants
from .context_memory import norm
from .context_report import score
from .intent_report import analysis, compact, confusion, evaluate, events, rates
from .motion_bench import SPLITS
from .retrieval_policy import SEEDS
from .teaching_report import paired


def baselines(out, split, h, prior):
    versions = {k: np.load(out / f"{k}-{h}-{split}.npy") for k in ["chronos", "kalman"]}
    versions.update(
        {k: np.asarray(prior["byWindow"][k]["xy"]) for k in ["hold", "velocity"]}
    )
    seeds = {}
    for key in ("patch", "linear"):
        runs = [np.load(out / f"{key}-{h}-{split}-{s}.npy") for s in SEEDS]
        versions[key] = np.mean(runs, axis=0)
        seeds[key] = runs
    return versions, seeds


def diagnose(logs, refs, ys):
    # Backward residual is in decoded pixels, point prediction errors in normalized units.
    r = {z["code"]: z for z in logs}
    aligned = [r[v["code"]] for v in refs]
    for k, a in zip(refs, aligned, strict=True):
        if [k["width"], k["height"]] != a["size"]:
            raise ValueError("Frame resolution")
    fb = np.array([a["back"] for a in aligned])[:, 32:]
    truth = np.array([v["xy"][32:] for v in refs])
    rows = []
    for lo, hi in [(0, 2), (2, 5), (5, 10), (10, np.inf)]:
        mask = (lo <= fb) & (fb < hi)
        item = {
            "lo": lo,
            "hi": int(hi) if np.isfinite(hi) else None,
            "count": int(mask.sum()),
        }
        for name, p in ys.items():
            item[name] = float(norm(p - truth)[mask].mean()) if mask.any() else None
        rows.append(item)
    return rows


def results(out, split, refs, old, h, cal, logs):
    prior = old[str(h)]
    data = analysis(refs)
    x = data[0]
    truth, heading = events(data, x[:, 32:], 32)
    np.testing.assert_array_equal(truth, prior["truth"])
    methods, seeds = baselines(out, split, h, prior)
    if split == "validation":
        errors = {
            k: float(norm(methods[k] - x[:, 32:]).mean()) for k in ("chronos", "patch")
        }
        choice = min(errors, key=errors.get)
        params = {}
        for arm in errors:
            params[arm], sweep = calibrate(
                data,
                h,
                methods[arm],
                np.asarray(prior["byWindow"]["intent"]["xy"]),
                np.asarray(prior["heads"]["intent"]["pred"]),
                truth,
            )
            save(out / f"validation-grid-{h}-{arm}.json", sweep)
        cal[str(h)] = {
            **params[choice],
            "choice": choice,
            "validation": errors,
            "alternatives": params,
        }
    settings = cal[str(h)]
    adapted = variants(data, h, methods[settings["choice"]], prior, settings)
    other = "chronos" if settings["choice"] == "patch" else "patch"
    adapted["alternate"] = variants(
        data, h, methods[other], prior, settings["alternatives"][other]
    )["adaptive"]
    paths = {**adapted, **methods}
    stats = {}
    by = {}
    rows = []
    records = []
    for k, p in paths.items():
        if p.shape != x[:, 32:].shape or not np.isfinite(p).all():
            raise ValueError("Invalid forecast")
        phase, measure = evaluate(data, p, h, truth, heading)
        series = []
        for i, (ref, y) in enumerate(zip(refs, p, strict=True)):
            metrics = score({**ref, "sha256": ref["source"]}, y, h)
            metrics.update({key: float(v[i]) for key, v in measure.items()})
            metrics["pixel"] = float(
                norm((y - x[i, 32:]) * [ref["width"], ref["height"]]).mean()
            )
            series.append({"metrics": metrics})
            rows.append(
                {
                    "code": ref["code"],
                    "source": ref["source"],
                    "method": k,
                    "h": h,
                    **metrics,
                }
            )
        record = {
            q: float(np.mean([a["metrics"][q] for a in series]))
            for q in series[0]["metrics"]
        }
        by[k] = {"xy": compact(p), "phase": phase.tolist()}
        record.update(rates(confusion(truth, phase)))
        record["counts"] = np.bincount(phase.ravel(), minlength=3).tolist()
        stats[k] = record
        records.append({"arm": "real" if k == "adaptive" else k, "rows": series})
    if not np.isclose(
        stats["intent"]["ade"], prior["stats"]["intent"]["ade"], atol=1.0e-7
    ):
        raise ValueError("Reference mismatch")
    res = {
        "truth": truth.tolist(),
        "counts": np.bincount(truth.ravel(), minlength=3).tolist(),
        "settings": settings,
        "stats": stats,
        "byWindow": by,
        "comparisons": paired(
            records, refs, tuple(k for k in paths if k != "adaptive")
        ),
        "perSeed": {
            k: [float(norm(y - x[:, 32:]).mean()) for y in a] for k, a in seeds.items()
        },
    }
    if split == "legacy":
        res["reliability"] = diagnose(logs, refs, paths)
    return res, rows


def main(live, intent, out):
    report = out / "public"
    report.mkdir(exist_ok=True)
    meta = read(out / "baselines.json")
    logs = read(out / "audit.json")["rows"]
    if digest(Path(__file__).with_name("motion_bench.py")) != meta["script"]:
        raise ValueError("Changed benchmark")
    for z in meta["runs"]:
        if digest(out / "{arm}-{h}-{seed}.pt".format(**z)) != z["sha256"]:
            raise ValueError("Changed baseline")
    cal = {}
    for split in SPLITS:
        old = read(intent / "public" / f"{split}.json")
        refs = old["references"]
        if meta["order"][split] != [v["code"] for v in refs]:
            raise ValueError("Sample ordering")
        report_data = {
            "references": refs,
            "setup": old["setup"],
            "kalman": meta["kalman"],
        }
        if split == "legacy":
            report_data["audit"] = [
                next(z for z in logs if z["code"] == r["code"]) for r in refs
            ]
        allrows = []
        for h in (32, 4):
            bundle, rows = results(out, split, refs, old, h, cal, logs)
            report_data[str(h)] = bundle
            allrows.extend(rows)
            print(split, h, bundle["stats"]["adaptive"]["ade"], flush=True)
        if split == "validation":
            save(out / "settings.json", cal)
        save(report / f"{split}.json", report_data)
        with (report / f"{split}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(allrows[0]))
            writer.writeheader()
            writer.writerows(allrows)
    with zipfile.ZipFile(report / "motion.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob("*"):
            if not f.is_file() or "external" in f.relative_to(out).parts:
                continue
            if f.suffix in {".pt", ".npy", ".csv", ".json"}:
                z.write(f, f.relative_to(out))
        for f in ("observation_audit", "motion_bench", "motion_report", "audit_memory"):
            z.write(Path(__file__).with_name(f + ".py"), f"learning/{f}.py")
    print("Published")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("live", "intent", "out"):
        cli.add_argument(k, type=Path)
    main(**vars(cli.parse_args()))
