"""Retrain matched continuous decoders. Freeze all choices before scoring held-out rows."""

import argparse
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from ..files import digest, read, save
from ..studio.records import Records
from .phase_memory import PhaseMemory
from .retrieval_policy import EPOCHS, SEEDS, Policy
from .state_retrieval import ARMS
from .teaching_study import BATCH, evaluate, fit, load_corpus, objective


class PhasePolicy(Policy):
    """Smooth the shared decoder, including the no-graph control, during training."""

    def __init__(self, base, n_features):
        super().__init__(base, n_features)
        # Use at most four cycles of temporal queries. The filter acts on
        # the predicted curve, never on the reference or evaluation targets.
        self.phase[:, 5:9] = 0
        self.phase[:, 13:] = 0
        t = torch.arange(33, dtype=torch.float32)
        kernel = torch.exp(-0.5 * ((t[:, None] - t[None, :]) / 1.55) ** 2)
        kernel /= kernel.sum(1, keepdim=True)
        # Remove the affine part before smoothing to preserve overall drift.
        design = torch.stack([torch.ones_like(t), t / 32], dim=1)
        proj = design @ torch.linalg.pinv(design)
        self.register_buffer("smooth", proj + kernel @ (torch.eye(33) - proj))

    def forward(self, visual, x, stat, g, guide):
        raw = super().forward(visual, x, stat, g, guide)
        y = F.pad(raw[:, :, 1], (1, 0)) @ self.smooth.T
        y = y[:, 1:] - y[:, :1] * torch.exp(-self.phase[:, 0] * 12)
        return torch.stack([raw[:, :, 0], y], dim=2)


def phase_loss(pred, target, limit):
    def shape(z):
        signal = F.pad(z[:, :, 1], (1, 0))
        t = torch.linspace(-1.0, 1.0, signal.size(1), device=z.device)
        signal = (
            signal - signal.mean(1, keepdim=True) - (signal @ t)[:, None] * t / (t @ t)
        )
        ordered = signal.sort(1).values
        amp = ordered[:, 24] - ordered[:, 8]
        # For a sinusoid, total variation / swing scales with cycle count.
        # Use a smooth surrogate during fitting. Scoring still counts turns.
        activity = signal.diff(dim=1).abs().sum(1) / (signal.std(1) + 0.08)
        return amp, activity

    a, c = shape(pred)
    ref, cycles = shape(target)
    # Tilt the amplitude term against collapse while supervising each curve.
    gain = F.relu(ref - a).mean()
    cadence = F.smooth_l1_loss(torch.log1p(c), torch.log1p(cycles), beta=0.25)
    return objective(pred, target, limit) + 0.25 * gain + 0.28 * cadence


def run(base, source, dest):
    if source.resolve() == dest.resolve():
        raise ValueError("Use an independent run directory")
    dest.mkdir(exist_ok=True, parents=True)
    train, val, test, prior, hmm, visual, graph_hash, base_hash, prior_hash = (
        load_corpus(base, source)
    )
    pilot = read(source / "study/locked.json")
    if (pilot["graph"], pilot["base"], pilot["prior"]) != (
        graph_hash,
        base_hash,
        prior_hash,
    ):
        raise ValueError("Pilot mismatch")
    bank = PhaseMemory(train, prior, hmm)
    plans = [("study", arm, seed) for seed in SEEDS for arm in ARMS]
    plans.extend(("no_rotation", "real", seed) for seed in SEEDS)
    meta = {
        "schema": "teaching-phase-v1",
        "corpus": source.name,
        "study": dest.name,
        "graph": graph_hash,
        "base": base_hash,
        "prior": prior_hash,
        "pilot": digest(source / "study/locked.json"),
        "gpu": torch.cuda.get_device_name(),
        "train": len(train),
        "trainSources": len(set(bank.sources)),
        "seeds": list(SEEDS),
        "epochs": EPOCHS,
        "batch": BATCH,
        "code": {
            f: digest(Path(__file__).with_name(f + ".py"))
            for f in (
                "phase_memory",
                "phase_study",
                "teaching_memory",
                "teaching_study",
                "retrieval_policy",
                "state_retrieval",
            )
        },
    }
    progress = dest / "fitting.json"
    doc = (
        read(progress)
        if progress.exists()
        else dict(meta, runs=[], started=time.time())
    )
    if any(doc[k] != v for k, v in meta.items()):
        raise ValueError("Incompatible run, use a fresh folder")
    for i, (group, arm, seed) in enumerate(plans):
        out = dest / group
        out.mkdir(exist_ok=True)
        if i < len(doc["runs"]):
            entry = doc["runs"][i]
            if (entry["group"], entry["arm"], entry["seed"]) != (
                group,
                arm,
                seed,
            ) or digest(out / f"{arm}-{seed}.pt") != entry["checkpoint"]:
                raise ValueError("Stale run")
            continue
        if (dest / "locked.json").exists():
            raise ValueError("Study already frozen")
        bank.aligned = group == "study"
        print("fit", i + 1, group, arm, seed, flush=True)
        entry = fit(
            base,
            out,
            bank,
            visual,
            train,
            val,
            arm,
            seed,
            policy=PhasePolicy,
            criterion=phase_loss,
        )
        doc["runs"].append(dict(entry, group=group))
        save(progress, doc)
        print(
            "completed",
            i + 1,
            arm,
            seed,
            entry["epoch"],
            round(entry["seconds"], 1),
            flush=True,
        )
    lock = dest / "locked.json"
    if not lock.exists():
        save(lock, dict(doc, locked=time.time()))
    frozen = read(lock)
    if len(frozen["runs"]) != len(plans) or any(frozen[k] != v for k, v in doc.items()):
        raise ValueError("Invalid freeze")
    for group in ("study", "no_rotation"):
        sub = dict(
            frozen,
            fullLock=digest(lock),
            runs=[r for r in frozen["runs"] if r["group"] == group],
        )
        item = dest / group / "locked.json"
        if not item.exists():
            save(item, sub)
        if read(item) != sub:
            raise ValueError("Group mismatch")
    for fold, rows in [("validation", val), ("test", test)]:
        for group in ("study", "no_rotation"):
            folder = dest / group
            bank.aligned = group == "study"
            if not (folder / (fold + "-evaluation.json")).exists():
                evaluate(
                    base,
                    folder,
                    bank,
                    visual,
                    rows,
                    fold,
                    read(folder / "locked.json"),
                    policy=PhasePolicy,
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    run(Records().base, args.source, args.dest)
