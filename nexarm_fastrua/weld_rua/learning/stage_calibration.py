"""Post-hoc train-prior correction. Frozen weights, same inputs, no test-based parameter selection."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..files import digest, read, save
from ..studio.records import Records
from .retrieval_policy import restore
from .stage_memory import StageMemory, trace
from .stage_policy import StagePolicy
from .stage_report import timing
from .state_retrieval import metrics, prefix
from .teaching_study import BATCH, inputs, load_corpus, mini


def class_prior(train):
    if not train or any(r["split"] != "train" for r in train):
        raise ValueError("Class priors require training originals only")
    labels = np.concatenate([trace(r, r["xy"][32:])[0] for r in train])
    counts = np.bincount(labels, minlength=3)
    if np.min(counts) == 0:
        raise ValueError("Stage missing from training")
    return counts, counts / counts.sum()


@torch.no_grad()
def rescore(base, folder, bank, visual, rows, refs, entry, prior):
    seed, arm = entry["seed"], entry["arm"]
    path = folder / f"{arm}-{seed}.pt"
    if digest(path) != entry["checkpoint"]:
        raise ValueError("Checkpoint changed")
    net = StagePolicy(base, bank.features.shape[1] + 1).cuda().eval()
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=False
    )
    bias = net.action[-1].bias[:3]
    original = bias.clone()
    calibrated = original - torch.tensor(
        np.log(prior), dtype=original.dtype, device=original.device
    )
    values, frames, paths = inputs(
        [prefix(r) for r in rows], bank, visual, arm, seed, False
    )
    pred = []
    for i in range(0, len(rows), BATCH):
        batch = mini(values, slice(i, i + BATCH))
        bias.copy_(original)
        raw = net(*batch)[0].cpu().numpy()
        # Apply before allocating slow steps and mixing the two moving speeds.
        bias.copy_(calibrated)
        selected, _, logits, _, *_ = net(*batch)
        for j, (p, q, s) in enumerate(
            zip(
                raw,
                selected.cpu().numpy(),
                logits.softmax(-1).cpu().numpy(),
                strict=True,
            )
        ):
            idx = i + j
            ref = refs[idx]
            old = entry["rows"][idx]
            if (
                old["code"] != ref["code"]
                or old["retrieved"] != paths[idx]
                or not np.allclose(
                    restore(p, frames[idx]), old["pred"], rtol=1e-5, atol=1e-6
                )
            ):
                raise ValueError("Checkpoint replay differs")
            y = restore(q, frames[idx])
            stage, speed = trace(rows[idx], y)
            pred.append(
                {
                    "code": ref["code"],
                    "pred": y.tolist(),
                    "prob": s.tolist(),
                    "state": stage.tolist(),
                    "speed": (100 * speed).tolist(),
                    "confusion": timing(ref, stage),
                    "headConfusion": timing(ref, s.argmax(1)),
                    "metrics": metrics(rows[idx], y),
                }
            )
    return {
        "seed": seed,
        "arm": arm,
        "group": entry["group"],
        "checkpoint": entry["checkpoint"],
        "rows": pred,
    }


def calibrate(base, source, dest):
    train, val, test, prior, hmm, visual, graph, bhash, phash = load_corpus(
        base, source
    )
    bank = StageMemory(train, prior, hmm)
    counts, proportions = class_prior(train)
    lock = read(dest / "locked.json")
    if (graph, bhash, phash) != (lock["graph"], lock["base"], lock["prior"]):
        raise ValueError("Wrong sources")
    for name, sha in lock["code"].items():
        if digest(Path(__file__).with_name(name + ".py")) != sha:
            raise ValueError("Implementation changed")
    for fold, rows in (("validation", val), ("test", test)):
        runs = []
        for group in ("study", "no_state"):
            folder = dest / group
            bank.no_state = group == "no_state"
            old = read(folder / (fold + "-evaluation.json"))
            if (
                old["fullLock"] != digest(dest / "locked.json")
                or old["partition"] != fold
            ):
                raise ValueError("Wrong freeze")
            for entry in old["runs"]:
                runs.append(
                    rescore(
                        base,
                        folder,
                        bank,
                        visual,
                        rows,
                        old["references"],
                        entry,
                        proportions,
                    )
                )
        save(
            dest / (fold + "-calibration.json"),
            {
                "fullLock": old["fullLock"],
                "counts": counts.tolist(),
                "partition": fold,
                "implementation": digest(Path(__file__)),
                "runs": runs,
            },
        )
        print("corrected and replayed", fold, len(runs), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    calibrate(Records().base, args.source, args.dest)
