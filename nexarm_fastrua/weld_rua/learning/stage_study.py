"""Paired stage-conditioned trials with a frozen source split and a retrained edge control."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from ..files import digest, read, save
from ..studio.records import Records
from .retrieval_policy import EPOCHS, SEEDS, restore
from .stage_memory import CONTEXT_END, StageMemory, trace
from .stage_policy import StagePolicy, stage_loss
from .state_retrieval import ARMS, metrics, physical, prefix
from .teaching_study import BATCH, fit, inputs, load_corpus, mini

IMPLEMENTATIONS = (
    "stage_study",
    "stage_policy",
    "stage_memory",
    "phase_study",
    "phase_memory",
    "teaching_study",
    "teaching_memory",
    "retrieval_policy",
    "state_retrieval",
)


@torch.no_grad()
def predict(base, bank, visual, folder, rows, entry):
    arm, seed = entry["arm"], entry["seed"]
    ckpt = folder / f"{arm}-{seed}.pt"
    if digest(ckpt) != entry["checkpoint"]:
        raise ValueError("Checkpoint mismatch")
    net = StagePolicy(base, bank.features.shape[1] + 1).cuda().eval()
    weights = torch.load(ckpt, map_location="cpu", weights_only=True)
    if set(weights) != {k for k, v in net.named_parameters() if v.requires_grad}:
        raise ValueError("Incomplete stage adapter")
    net.load_state_dict(weights, strict=False)
    tensors, frames, paths = inputs(
        [prefix(r) for r in rows], bank, visual, arm, seed, False
    )
    scores = []
    for start in range(0, len(rows), BATCH):
        *args, g, h = mini(tensors, slice(start, start + BATCH))
        path, raw, logits, share, *_ = net(*args, g, h)
        zero = torch.zeros_like(g)
        context = h.clone()
        context[:, :, :2] = 0
        context[:, :, CONTEXT_END:] = 0
        pred = {"metrics": path, "masked": net(*args, zero, context)[0]}
        if arm == "none" and not torch.equal(pred["metrics"], pred["masked"]):
            raise ValueError("No graph should have no experience features")
        if arm == "real":
            # Separate inherited path token, action guide and graph-state inputs.
            no_prior = h.clone()
            no_prior[:, :, CONTEXT_END:] = 0
            action = context.clone()
            action[:, :, :2] = h[:, :, :2]
            state = context.clone()
            state[:, :, CONTEXT_END:] = h[:, :, CONTEXT_END:]
            pred.update(
                pathOnly=net(*args, g, context)[0],
                guideOnly=net(*args, zero, action)[0],
                stateOnly=net(*args, zero, state)[0],
                muteState=net(*args, g, no_prior)[0],
                raw=raw,
            )
        arrays = {k: v.cpu().numpy() for k, v in pred.items()}
        for j in range(len(g)):
            i = start + j
            r = rows[i]
            forecasts = {k: restore(v[j], frames[i]) for k, v in arrays.items()}
            y = forecasts["metrics"]
            label, speed = trace(r, y)
            aux = {
                "prob": logits[j].softmax(-1).tolist(),
                "fraction": share[j].item(),
                "state": label.tolist(),
                "speed": (100 * speed).tolist(),
                "prior": h[j, :, CONTEXT_END:].tolist(),
            }
            scores.append(
                dict(
                    code=r["code"],
                    pred=y.tolist(),
                    style=physical(r, y),
                    retrieved=paths[i],
                    response=float(
                        np.linalg.norm(y - forecasts["masked"], axis=1).mean()
                    ),
                    stage=aux,
                    **{k: metrics(r, v) for k, v in forecasts.items()},
                )
            )
    return dict(entry, rows=scores)


def run(base, source, phase, dest):
    if dest.resolve() in (phase.resolve(), source.resolve()):
        raise ValueError("Use a separate output directory")
    dest.mkdir(parents=True, exist_ok=True)
    train, val, test, prior, hmm, visual, graph_hash, base_hash, prior_hash = (
        load_corpus(base, source)
    )
    old = read(phase / "locked.json")
    if (old["graph"], old["base"], old["prior"]) != (graph_hash, base_hash, prior_hash):
        raise ValueError("Different source data")
    bank = StageMemory(train, prior, hmm)
    plans = [("study", arm, s) for arm in ARMS for s in SEEDS] + [
        ("no_state", "real", s) for s in SEEDS
    ]
    identity = dict(
        schema="teaching-stage-v1",
        study=dest.name,
        corpus=source.name,
        graph=graph_hash,
        base=base_hash,
        prior=prior_hash,
        pilot=digest(phase / "locked.json"),
        train=len(train),
        trainSources=len(set(bank.sources)),
        gpu=torch.cuda.get_device_name(),
        seeds=list(SEEDS),
        epochs=EPOCHS,
        batch=BATCH,
        code={f: digest(Path(__file__).with_name(f + ".py")) for f in IMPLEMENTATIONS},
    )
    progress = dest / "fitting.json"
    obj = (
        read(progress)
        if progress.exists()
        else dict(identity, runs=[], started=time.time())
    )
    if any(obj[k] != v for k, v in identity.items()):
        raise ValueError("Cannot resume different stage experiment")
    lock = dest / "locked.json"
    for i, (group, arm, seed) in enumerate(plans):
        folder = dest / group
        folder.mkdir(exist_ok=True)
        if i < len(obj["runs"]):
            v = obj["runs"][i]
            if (v["group"], v["arm"], v["seed"]) != (group, arm, seed) or digest(
                folder / f"{arm}-{seed}.pt"
            ) != v["checkpoint"]:
                raise ValueError("Training record mismatch")
            continue
        if lock.exists():
            raise ValueError("Already frozen")
        bank.no_state = group == "no_state"
        print("fit", i + 1, group, arm, seed, flush=True)
        v = fit(
            base,
            folder,
            bank,
            visual,
            train,
            val,
            arm,
            seed,
            policy=StagePolicy,
            criterion=stage_loss,
        )
        obj["runs"].append(dict(v, group=group))
        save(progress, obj)
        print(
            "completed",
            i + 1,
            arm,
            seed,
            v["epoch"],
            round(v["seconds"], 1),
            flush=True,
        )
    if not lock.exists():
        save(lock, dict(obj, locked=time.time()))
    frozen = read(lock)
    if any(frozen[k] != v for k, v in obj.items()) or len(frozen["runs"]) != len(plans):
        raise ValueError("Frozen runs changed")
    for group in ("study", "no_state"):
        sub = dest / group / "locked.json"
        doc = dict(
            frozen,
            fullLock=digest(lock),
            runs=[r for r in frozen["runs"] if r["group"] == group],
        )
        if not sub.exists():
            save(sub, doc)
        if read(sub) != doc:
            raise ValueError("Group has changed")
    for fold, rows in [("validation", val), ("test", test)]:
        refs = []
        for r in rows:
            future = r["xy"][32:]
            state, speed = trace(r, future)
            refs.append(
                dict(
                    code=r["code"],
                    source=r["sha256"],
                    xy=r["xy"],
                    times=r["times"],
                    mode=r["mode"],
                    rhythm=r["profile"]["rhythm"],
                    video=r["video"],
                    query=bank.query(prefix(r), "none", 0)["rhythm"],
                    style=physical(r, future),
                    state=state.tolist(),
                    speed=(100 * speed).tolist(),
                )
            )
        for group in ("study", "no_state"):
            folder = dest / group
            file = folder / (fold + "-evaluation.json")
            if file.exists():
                continue
            bank.no_state = group == "no_state"
            doc = read(folder / "locked.json")
            runs = [
                predict(base, bank, visual, folder, rows, entry)
                for entry in doc["runs"]
            ]
            save(
                file,
                dict(
                    doc,
                    runs=runs,
                    references=refs,
                    partition=fold,
                    validation=len(rows),
                    finished=time.time(),
                    freeze=digest(folder / "locked.json"),
                ),
            )
            print("scored", fold, group, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ["source", "phase", "dest"]:
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    run(Records().base, a.source, a.phase, a.dest)
