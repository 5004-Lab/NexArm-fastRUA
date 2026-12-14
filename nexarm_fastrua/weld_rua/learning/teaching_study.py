"""Predeclare the source split, tune only on validation, then open the test partition once."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..files import digest, read, save
from ..studio.records import Records
from .fast_rua import check_base
from .retrieval_cache import PROMPT
from .retrieval_policy import EPOCHS, SEEDS, Policy, loss_fn, record, restore
from .state_retrieval import ARMS, metrics, physical, prefix
from .teaching_memory import TeachingMemory

BATCH = 16
FOLDS = ("train", "validation", "test")


def verify(rows):
    if len({r["code"] for r in rows}) != len(rows):
        raise ValueError("Duplicate window")
    seen = {}
    for r in rows:
        source, fold = r["sha256"], r["split"]
        if fold not in FOLDS or not source or seen.setdefault(source, fold) != fold:
            raise ValueError("Source overlap")
        if not r["times"][0] <= r["frame_time"] <= r["times"][31]:
            raise ValueError("Frame outside prefix")
    if set(seen.values()) != set(FOLDS):
        raise ValueError("Missing partition")


def inputs(rows, mem, visual, arm, seed, supervise):
    traces = []
    frames = []
    records = []
    normal = (mem.keys.mean(0), mem.spread)
    for r in rows:
        q = mem.query(prefix(r), arm, seed)
        f = q["frame"]
        args = record(q, visual[r["code"]], normal)
        if supervise:
            y = (
                ((np.asarray(r["xy"][32:]) - f["last"]) * f["wh"])
                @ f["rotation"]
                / f["scale"]
            )
            limit = f["dwell"] * np.diff(r["times"][31:]) / f["scale"]
            args.extend([torch.tensor(z, dtype=torch.float32) for z in (y, limit)])
        records.append(args)
        frames.append(f)
        traces.append(q["trace"])
    return [torch.stack(v) for v in zip(*records, strict=True)], frames, traces


def objective(out, target, limit):
    # The lateral interquartile span and local velocity complement the FFT loss.
    def lateral_iqr(x):
        y = F.pad(x[:, :, 1], (1, 0))
        t = torch.linspace(-1, 1, y.size(1), device=x.device)
        y = y - (y @ t)[:, None] * t / (t @ t)
        ordered = y.sort(dim=1).values
        return ordered[:, 24] - ordered[:, 8]

    amp = F.smooth_l1_loss(lateral_iqr(out), lateral_iqr(target), beta=0.2)
    velocity = F.smooth_l1_loss(
        F.pad(out, (0, 0, 1, 0)).diff(dim=1),
        F.pad(target, (0, 0, 1, 0)).diff(dim=1),
        beta=0.08,
    )
    return loss_fn(out, target, limit) + 0.18 * amp + 0.3 * velocity


def mini(tensors, idx):
    return [x[idx].cuda() for x in tensors]


@torch.no_grad()
def evaluate_loss(net, data, criterion=objective):
    total = 0.0
    net.eval()
    size = len(data[0])
    for start in range(0, size, BATCH):
        *args, y, limit = mini(data, slice(start, start + BATCH))
        total += float(criterion(net(*args), y, limit)) * len(y)
    return total / size


def fit(
    base, out, mem, visual, train, val, arm, seed, *, policy=Policy, criterion=objective
):
    start = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = policy(base, mem.features.shape[1] + 1).cuda()
    pars = {k: v for k, v in net.named_parameters() if v.requires_grad}
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for k, p in pars.items() if k.startswith("block.")],
                "lr": 1e-4,
            },
            {
                "params": [p for k, p in pars.items() if not k.startswith("block.")],
                "lr": 4e-4,
            },
        ],
        weight_decay=0.01,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=2e-5)
    training = inputs(train, mem, visual, arm, seed, True)[0]
    validation = inputs(val, mem, visual, arm, seed, True)[0]
    losses = []
    history = []
    best = float("inf")
    selected = None
    parameters = None
    for epoch in range(1, EPOCHS + 1):
        net.train()
        order = rng.permutation(len(train))
        total = 0.0
        for i in range(0, len(order), BATCH):
            *args, y, threshold = mini(training, order[i : i + BATCH])
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(*args), y, threshold)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(pars.values()), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(y)
        schedule.step()
        losses.append(total / len(train))
        value = evaluate_loss(net, validation, criterion)
        history.append(value)
        if value < best:
            selected, best = epoch, value
            parameters = {k: v.detach().cpu().clone() for k, v in pars.items()}
        save(
            out / "progress.json",
            {
                "seed": seed,
                "arm": arm,
                "epoch": epoch,
                "losses": losses,
                "validation": history,
            },
        )
    if not selected:
        raise ValueError("No finite validation loss")
    checkpoint = out / f"{arm}-{seed}.pt"
    torch.save(parameters, checkpoint)
    entry = {
        "arm": arm,
        "seed": seed,
        "losses": losses,
        "validationLoss": history,
        "epoch": selected,
        "seconds": time.time() - start,
        "checkpoint": digest(checkpoint),
        "parameters": sum(p.numel() for p in pars.values()),
    }
    if arm == "shuffled":
        entry["assignment"] = dict(
            zip(mem.codes, [mem.codes[j] for j in mem.permutation(seed)], strict=True)
        )
    return entry


@torch.no_grad()
def rollout(net, rows, mem, visual, entry):
    # Only the prefix is available during inference. Score against suffixes afterwards.
    arm = entry["arm"]
    x, frames, traces = inputs(
        [prefix(r) for r in rows], mem, visual, arm, entry["seed"], False
    )
    out = []
    for i in range(0, len(rows), BATCH):
        args = mini(x, slice(i, i + BATCH))
        common = args[:3]
        graph, guide = args[3:]
        zg, zy = torch.zeros_like(graph), torch.zeros_like(guide)
        preds = {"metrics": net(*args), "masked": net(*common, zg, zy)}
        if arm == "real":
            preds.update(
                pathOnly=net(*common, graph, zy), guideOnly=net(*common, zg, guide)
            )
        if arm == "none" and not torch.equal(preds["metrics"], preds["masked"]):
            raise ValueError("No-graph changed")
        arrays = {k: v.cpu().numpy() for k, v in preds.items()}
        for j in range(len(graph)):
            r, f = rows[i + j], frames[i + j]
            paths = {k: restore(v[j], f) for k, v in arrays.items()}
            y = paths["metrics"]
            scores = {k: metrics(r, v) for k, v in paths.items()}
            out.append(
                dict(
                    code=r["code"],
                    pred=y.tolist(),
                    style=physical(r, y),
                    retrieved=traces[i + j],
                    response=float(np.linalg.norm(y - paths["masked"], axis=1).mean()),
                    **scores,
                )
            )
    return dict(entry, rows=out)


def evaluate(base, folder, mem, visual, rows, fold, lock, *, policy=Policy):
    references = [
        {
            "code": r["code"],
            "source": r["sha256"],
            "xy": r["xy"],
            "times": r["times"],
            "mode": r["mode"],
            "rhythm": r["profile"]["rhythm"],
            "video": r["video"],
            "query": mem.query(prefix(r), "none", 0)["rhythm"],
            "style": physical(r, r["xy"][32:]),
        }
        for r in rows
    ]
    runs = []
    for entry in lock["runs"]:
        path = folder / f"{entry['arm']}-{entry['seed']}.pt"
        if digest(path) != entry["checkpoint"]:
            raise ValueError("Training lock mismatch")
        net = policy(base, mem.features.shape[1] + 1).cuda().eval()
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if set(weights) != {k for k, v in net.named_parameters() if v.requires_grad}:
            raise ValueError("Adapter mismatch")
        net.load_state_dict(weights, strict=False)
        runs.append(rollout(net, rows, mem, visual, entry))
        del net
    result = dict(
        lock,
        runs=runs,
        validation=len(rows),
        partition=fold,
        references=references,
        finished=time.time(),
        freeze=digest(folder / "locked.json"),
    )
    save(folder / (fold + "-evaluation.json"), result)
    print(fold, len(rows), len(runs), flush=True)


def load_corpus(base, root):
    corpus = root / "corpus"
    graph = read(corpus / "graph.json")
    verify(graph["rows"])
    frozen = torch.load(root / "frozen.pt", map_location="cpu", weights_only=True)
    if (
        frozen["base"] != check_base(base)
        or frozen["prompt"] != PROMPT
        or frozen["graph"] != digest(corpus / "graph.json")
        or graph["prior_sha256"] != digest(corpus / "prior.json")
    ):
        raise ValueError("Model or corpus changed")
    visual = dict(zip(frozen["codes"], frozen["hidden"], strict=True))
    if set(visual) != {r["code"] for r in graph["rows"]}:
        raise ValueError("Missing image")
    train, val, test = (
        [r for r in graph["rows"] if r["split"] == split] for split in FOLDS
    )
    return (
        train,
        val,
        test,
        read(corpus / "prior.json"),
        graph["kinetic"],
        visual,
        frozen["graph"],
        frozen["base"],
        graph["prior_sha256"],
    )


def run(base, root):
    folder = root / "study"
    folder.mkdir(exist_ok=True)
    train, val, test, prior, hmm, visual, graph_hash, base_hash, prior_hash = (
        load_corpus(base, root)
    )
    mem = TeachingMemory(train, prior, hmm)
    meta = {
        "schema": "teaching-v3",
        "corpus": root.name,
        "graph": graph_hash,
        "base": base_hash,
        "prior": prior_hash,
        "gpu": torch.cuda.get_device_name(),
        "train": len(train),
        "trainSources": len(set(mem.sources)),
        "seeds": list(SEEDS),
        "epochs": EPOCHS,
        "batch": BATCH,
    }
    if (folder / "locked.json").exists():
        lock = read(folder / "locked.json")
        if any(lock[k] != v for k, v in meta.items()):
            raise ValueError("Create a new study directory")
    else:
        entries = []
        lock = dict(meta, started=time.time(), runs=entries)
        if (folder / "fitting.json").exists():
            lock = read(folder / "fitting.json")
            if any(lock[k] != v for k, v in meta.items()):
                raise ValueError("Stale resume")
            entries = lock["runs"]
        for seed in SEEDS:
            for arm in ARMS:
                if any(x["seed"] == seed and x["arm"] == arm for x in entries):
                    continue
                entry = fit(base, folder, mem, visual, train, val, arm, seed)
                entries.append(entry)
                save(folder / "fitting.json", lock)
                print(
                    "trained",
                    arm,
                    seed,
                    entry["epoch"],
                    round(entry["seconds"], 2),
                    flush=True,
                )
        if len(entries) != len(SEEDS) * 3:
            raise ValueError("Incomplete training")
        lock["locked"] = time.time()
        save(folder / "locked.json", lock)
    for name, rows in [("validation", val), ("test", test)]:
        if not (folder / (name + "-evaluation.json")).exists():
            evaluate(base, folder, mem, visual, rows, name, lock)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    run(Records().base, args.root)
