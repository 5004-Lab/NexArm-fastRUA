"""Train, lock, then evaluate open-loop and strictly preceding-observation rollouts."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from ..files import digest, read, save
from .context_memory import CUTS, EVAL, encode, load, neighbors
from .context_policy import ContextPolicy, batch, loss, permutation
from .retrieval_policy import SEEDS
from .state_retrieval import ARMS

GROUPS = (*ARMS, "motion")


def prepare(groups, visual, hmm, device):
    bank = encode(groups["train"], CUTS, visual, hmm, device, targets=True)
    # Principal directions fit exclusively on the training frame embeddings.
    _, _, v = torch.linalg.svd(bank["visual"], full_matrices=False)
    basis = v[:12].T
    std = (bank["visual"] @ basis).std(0).clamp_min(0.01)

    def finish(q):
        q["projection"] = (q["visual"] @ basis / std).clamp(-3, 3)
        neighbors(bank, q, device, motion_only=True)
        return neighbors(bank, q, device)

    val = encode(groups["validation"], [32], visual, hmm, device, targets=True)
    return finish(bank), finish(val), finish, basis, std


def fit(bank, val, folder, arm, seed, device):
    torch.manual_seed(seed)
    count = len(bank["x"])
    order = permutation(count, seed, device)
    model = ContextPolicy(bank["x"].size(1) + bank["projection"].size(1)).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.025)
    epochs = 20
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=0.00015)
    path = folder / f"{arm}-{seed}.pt"
    history = []
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        losses = []
        for i in torch.randperm(count, device=device).split(256):
            pred = model(*batch(bank, bank, order, i, arm))[0]
            obj = loss(pred, bank["y"][i])
            optim.zero_grad(set_to_none=True)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            losses.append(obj.detach())
        sched.step()
        model.eval()
        with torch.no_grad():
            value = loss(
                model(*batch(val, bank, order, slice(None), arm))[0], val["y"]
            ).item()
        history.append([torch.stack(losses).mean().item(), value])
        if value < best:
            best = value
            torch.save(model.state_dict(), path)
            chosen = epoch + 1
    return {
        "arm": arm,
        "seed": seed,
        "epoch": chosen,
        "checkpoint": digest(path),
        "losses": history,
    }


def roll(paths, h):
    # A forecast starting at c consumes observations through c-1 only.
    if h not in (1, 4, 32):
        raise ValueError("Unknown refresh interval")
    return paths[:, ::h, :h].reshape(len(paths), 32, 2)


def reliability(paths, anchors):
    """Weighted scalar ridge on completed past forecasts. Never score a future at its origin."""
    forecasts = paths.copy()
    gain = np.ones(paths.shape[:2])
    for j in range(15, len(EVAL)):
        # Only transitions ending at or before the current observation are known.
        i = np.arange(max(j - 24, 0), j)
        change = anchors[:, i + 1] - anchors[:, i]
        pred = paths[:, i, 0] - anchors[:, i]
        energy = (pred**2 + change**2).sum(-1)
        reg = np.maximum(np.median(energy, axis=1, keepdims=True), 1e-10)
        w = 0.96 ** (j - i - 1) / (reg + energy)
        factor = ((w * (pred * change).sum(-1)).sum(1) + 0.5) / (
            (w * (pred**2).sum(-1)).sum(1) + 0.65
        )
        gain[:, j] = np.clip(factor, 0, 1.25)
        forecasts[:, j] = anchors[:, j, None] + gain[:, j, None, None] * (
            paths[:, j] - anchors[:, j, None]
        )
    return forecasts, gain


@torch.no_grad()
def predict(q, bank, folder, entry, device):
    seed, arm = entry["seed"], entry["arm"]
    path = folder / f"{arm}-{seed}.pt"
    if digest(path) != entry["checkpoint"]:
        raise ValueError("Changed checkpoint")
    model = ContextPolicy(bank["x"].shape[1] + bank["projection"].shape[1]).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    order = permutation(len(bank["x"]), seed, device)
    pred, gate, weight = model(*batch(q, bank, order, slice(None), arm))
    xy = (
        q["start"][:, None, :]
        + (pred * q["scale"][:, None, None] @ q["rot"].transpose(1, 2))
        / q["wh"][:, None, :]
    )
    raw = xy.cpu().numpy().reshape(-1, len(EVAL), 32, 2)
    anchors = q["start"].cpu().numpy().reshape(-1, len(EVAL), 2)
    paths, gain = reliability(raw, anchors)
    top = weight[:, :, 0].argmax(1)
    key = "local_" if arm == "motion" else ""
    donor = q[key + "match"].gather(1, top[:, None]).squeeze(1)

    def current(x):
        return x.cpu().numpy().reshape(-1, len(EVAL), *x.shape[1:])[:, -32:]

    return {
        **{str(h): roll(paths[:, -32:], h) for h in (1, 4, 32)},
        **{"raw" + str(h): roll(raw[:, -32:], h) for h in (1, 4, 32)},
        "gain": gain[:, -32:],
        "donor": current(donor),
        "weights": current(weight[:, :, 0].amax(1)),
        "gates": current(gate),
        "evidence": current(
            q[key + "scores"][torch.arange(len(top), device=device), top]
        ),
    }


def run(live, folder):
    device = "cuda"
    groups, hmm, visual, base = load(live, folder)
    print("Ready", torch.cuda.get_device_name(), {k: len(v) for k, v in groups.items()})
    bank, val, finish, basis, std = prepare(groups, visual, hmm, device)
    src = {
        f.name: digest(f)
        for f in Path(__file__).parent.glob("context_*.py")
        if f.name != "context_report.py"
    }
    meta = {"memory": digest(folder / "memory.json"), "base": base, "code": src}
    locked = folder / "locked.json"
    if not locked.exists():
        torch.save((basis.cpu(), std.cpu()), folder / "basis.pt")
        runs = []
        for seed in SEEDS:
            for arm in GROUPS:
                ts = time.time()
                entry = fit(bank, val, folder, arm, seed, device)
                runs.append(entry)
                print(arm, seed, entry["epoch"], round(time.time() - ts, 1))
                save(folder / "progress.json", runs)
        save(
            locked,
            dict(
                **meta,
                gpu=torch.cuda.get_device_name(),
                runs=runs,
                basis=digest(folder / "basis.pt"),
            ),
        )
    lock = read(locked)
    if (
        any(lock[k] != v for k, v in meta.items())
        or digest(folder / "basis.pt") != lock["basis"]
    ):
        raise ValueError("Frozen model or input changed")
    trained_basis, trained_std = torch.load(
        folder / "basis.pt", weights_only=True, map_location=device
    )
    basis.copy_(trained_basis)
    std.copy_(trained_std)
    for split in ("legacy", "test", "validation"):
        rows = groups[split]
        q = finish(encode(rows, EVAL, visual, hmm, device))
        out = folder / split
        out.mkdir(exist_ok=True)
        for entry in lock["runs"]:
            vals = predict(q, bank, folder, entry, device)
            np.savez_compressed(out / ("{arm}-{seed}.npz".format(**entry)), **vals)
        print("Finished", split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("live", type=Path)
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    run(a.live, a.folder)
