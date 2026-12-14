"""Refit small direction heads and evaluate against frozen, source-isolated runs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from nexarm_fastrua.weld_rua.files import DEFAULT, digest, key, read, save
from nexarm_fastrua.weld_rua.learning.directional import fit, predict


def forecast_rows(refs, predictions, controls, heads):
    for code, ref in refs.items():
        xy = np.asarray(ref["xy"])
        x, target = xy[:32], xy[32:]
        raw, independent = predictions[code], controls[code]
        outputs = {
            "base": (np.asarray(raw["pred"]), 1.0),
            "masked": (np.asarray(raw["off"]), 1.0),
            "control": (np.asarray(independent["pred"]), 1.0),
            "hold": (np.tile(x[-1], (32, 1)), 0.0),
            "geometry": predict(heads["plain"], x),
            "noGraph": predict(heads["plain"], x, independent["pred"]),
            "noLinks": predict(heads["plain"], x, raw["pred"]),
            "noPrior": predict(heads["selected"], x, raw["off"]),
            "kinematic": predict(heads["selected"], x),
            "linked": predict(heads["linked"], x, raw["pred"]),
            "single": predict(heads["single"], x, raw["pred"]),
            "selected": predict(heads["selected"], x, raw["pred"]),
        }
        for name, (track, gate) in outputs.items():
            error = np.linalg.norm(track - target, axis=1)
            line = track[-1] - x[-1]
            truth = target[-1] - x[-1]
            velocity = np.diff(np.vstack([x[-1], track]), axis=0)
            yield {
                "code": code,
                "source": ref["sha256"],
                "method": name,
                "gate": gate,
                "ade": error.mean(),
                "fde": error[-1],
                "dv": np.linalg.norm(
                    velocity - np.diff(xy[31:], axis=0), axis=1
                ).mean(),
                "travel": np.linalg.norm(velocity, axis=1).sum(),
                "observed_travel": np.linalg.norm(
                    np.diff(xy[31:], axis=0), axis=1
                ).sum(),
                "dx": line[0],
                "dy": line[1],
                "ref_dx": truth[0],
                "ref_dy": truth[1],
                "forward": int(line @ truth > 0),
            }


def evaluate(folder, out):
    s = read(folder / "state.json")
    control = read(folder / "control/state.json")
    if (
        s["status"] != "complete"
        or control["status"] != "complete"
        or s.get("control", False)
        or not control["control"]
        or folder.name != s["id"]
        or any(
            s[k] != control[k]
            for k in ("id", "corpus", "graph", "seed", "epoch", "base")
        )
    ):
        raise ValueError("Incompatible experiment")
    data = folder.parents[1] / "agent-runs" / key(s["corpus"])
    g = read(data / "graph.json")
    if (
        s["graph"] != digest(data / "graph.json")
        or g["id"] != s["corpus"]
        or digest(data / "prior.json") != g["prior_sha256"]
        or s.get("prior", g["prior_sha256"]) != g["prior_sha256"]
    ):
        raise ValueError("Graph mismatch")
    train = [r for r in g["rows"] if r["split"] == "train"]
    val = [r for r in g["rows"] if r["split"] == "validation"]
    refs = {r["code"]: r for r in val}
    if (
        not val
        or not all(r["sha256"] for r in val)
        or len(refs) != len(val)
        or len(train) != s["train"]
        or len(val) != s["validation"]
        or set(refs).intersection(r["code"] for r in train)
        or {r["sha256"] for r in train} & {r["sha256"] for r in val}
    ):
        raise ValueError("Inconsistent split")
    prior = read(data / "prior.json")
    fitted = fit(train, prior["edges"])
    model = dict(
        schema="direction-v2",
        id=s["id"],
        corpus=s["corpus"],
        graph=s["graph"],
        prior=g["prior_sha256"],
        **fitted,
    )

    def archive(path, epoch):
        batch = read(path / f"predictions-{epoch}.json")
        rows = {r["code"]: r for r in batch["rows"]}
        if (
            (batch["id"], batch["corpus"], batch["epoch"])
            != (s["id"], s["corpus"], epoch)
            or set(rows) != set(refs)
            or len(batch["rows"]) != len(refs)
        ):
            raise ValueError("Prediction mismatch")
        return rows

    results = []
    for epoch in range(1, s["epoch"] + 1):
        stats = forecast_rows(
            refs, archive(folder, epoch), archive(folder / "control", epoch), fitted
        )
        results.extend(dict(id=s["id"], epoch=epoch, **r) for r in stats)
    # Publish only coefficients and aggregate metrics. Private trajectories
    # and the full per-window CSV remain in the experiment directory.
    model["summary"] = {}
    for name in sorted({r["method"] for r in results}):
        batch = [r for r in results if r["epoch"] == s["epoch"] and r["method"] == name]
        model["summary"][name] = {
            k: float(np.mean([r[k] for r in batch]))
            for k in ("ade", "fde", "gate", "dv", "travel")
        }
    model["epoch"] = s["epoch"]
    save(out / (s["id"] + ".json"), model)
    print(
        s["id"],
        model["selected"]["method"],
        model["selected"]["score"],
        "ridge",
        model["selected"]["ridge"],
        "graph",
        model["selected"]["graph"],
    )
    for name in (
        "base",
        "hold",
        "geometry",
        "noGraph",
        "noLinks",
        "linked",
        "selected",
    ):
        subset = [
            r for r in results if r["epoch"] == s["epoch"] and r["method"] == name
        ]
        print(
            name,
            *(
                round(np.mean([r[k] for r in subset]).item(), 6)
                for k in ("ade", "fde", "dv", "gate")
            ),
            sum(r["forward"] for r in subset),
        )
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--live", type=Path, default=DEFAULT / "live")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("ids", nargs="+")
    args = p.parse_args()
    results = []
    for uid in args.ids:
        results.extend(evaluate(args.live / "policy-runs" / key(uid), args.out))
    with (args.out / "windows.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()
