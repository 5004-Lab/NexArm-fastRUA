"""Publish metrics and validated interventions without exposing model weights."""

import argparse
from pathlib import Path

from ..files import digest, read, save


def publish(folder, dest):
    data = read(folder / "results.json")
    replay = read(folder / "replay.json")
    if (
        not data.get("finished")
        or replay["study"] != digest(folder / "results.json")
        or replay["runs"] != len(data["runs"])
        or replay["windows"] != len(data["runs"]) * data["validation"]
        or not 0 <= replay["max_error"] <= 1e-5
    ):
        raise ValueError("Run the checkpoint replay for this exact study")
    rows = replay.pop("interventions")
    actions = {(x["seed"], x["code"]): x for x in rows}
    if (
        len(actions) != len(rows)
        or len(rows) != len(data["seeds"]) * data["validation"]
    ):
        raise ValueError("Invalid intervention count")
    for run in data["runs"]:
        if run["arm"] == "real":
            for row in run["rows"]:
                source = actions.pop((run["seed"], row["code"]))
                for k in ("pathOnly", "guideOnly"):
                    if source[k].keys() != row["metrics"].keys():
                        raise ValueError("Mismatched metric names")
                    row[k] = source[k]
    if actions:
        raise ValueError("Unmatched intervention")
    data["replay"] = replay
    save(dest, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    publish(args.folder, args.output)
