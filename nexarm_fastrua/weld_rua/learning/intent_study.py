"""Train matched intent interventions. Freeze all choices before scoring held-out videos."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from ..files import digest, read, save
from .context_memory import load
from .intent_memory import CUTS, attach, pack
from .intent_policy import GROUPS, IntentDecoder, build_inputs, objective, permute
from .retrieval_policy import SEEDS


def prepare(groups, visual, hmm, device):
    bank = pack(groups["train"], CUTS, visual, hmm, device, supervise=True)
    _, _, v = torch.linalg.svd(bank["visual"], full_matrices=False)
    basis = v[:10].T
    basis = basis / (bank["visual"] @ basis).std(0).clamp_min(0.01)
    attach(bank, bank, basis)

    def encode(rows, *, supervise=False):
        q = pack(rows, np.array([32]), visual, hmm, device, supervise=supervise)
        return attach(bank, q, basis)

    return bank, encode, basis


def decode(y, q):
    delta = (y @ q["rot"].transpose(1, 2)) * q["scale"][:, None, None]
    return q["start"] + delta / q["wh"][:, None]


def score(val, out):
    p = decode(out[0], val)
    true = decode(val["y"], val)
    dist = (p - true).norm(dim=-1)
    radius = lambda v: (v - val["start"]).norm(dim=2).amax(1)
    return (
        dist.mean()
        + 0.35 * dist[:, -1].mean()
        + 0.23 * (radius(p) - radius(true)).abs().mean()
    )


def fit(folder, bank, val, seed, arm, device):
    start = time.time()
    torch.manual_seed(seed)
    model = IntentDecoder(bank["x"].size(1)).to(device)
    order = permute(bank, seed)
    train = build_inputs(bank, bank, order, arm)
    evaluation = build_inputs(val, bank, order, arm)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.04)
    epochs = 18
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    history = []
    best = np.inf
    state = folder / f"{arm}-{seed}.pt"
    for ep in range(epochs):
        model.train()
        losses = []
        for i in torch.randperm(len(bank["x"]), device=device).split(384):
            forward = model(*(x[i] for x in train), arm=arm)
            loss = objective(
                forward,
                *(
                    bank[k][i]
                    for k in ("y", "direction", "event", "wh", "rot", "scale")
                ),
                arm,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()
            losses.append(loss.detach())
        scheduler.step()
        model.eval()
        with torch.no_grad():
            value = score(val, model(*evaluation, arm=arm)).item()
        history.append([torch.stack(losses).mean().item(), value])
        if value < best:
            best = value
            chosen = ep + 1
            torch.save(model.state_dict(), state)
    return {
        "arm": arm,
        "seed": seed,
        "epoch": chosen,
        "history": history,
        "seconds": time.time() - start,
        "sha256": digest(state),
    }


@torch.no_grad()
def predict(folder, bank, q, entry, device):
    seed, arm = entry["seed"], entry["arm"]
    path = folder / f"{arm}-{seed}.pt"
    if digest(path) != entry["sha256"]:
        raise ValueError("Unexpected checkpoint")
    model = IntentDecoder(bank["x"].size(1)).to(device)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    model.eval()
    order = permute(bank, seed)
    inputs = build_inputs(q, bank, order, arm)
    p, h, logits, w = model(*inputs, arm=arm)
    index = q["key"].gather(1, w.argmax(1))
    donor = order[index] if arm == "shuffled" else index
    return {
        "xy": decode(p, q).cpu().numpy(),
        "direction": (h @ q["rot"].transpose(1, 2)).cpu().numpy(),
        "states": logits.softmax(2).cpu().numpy(),
        "donor": donor.cpu().numpy(),
        "mass": w.amax(1).cpu().numpy(),
    }


def train(live, previous, folder):
    device = "cuda"
    folder.mkdir(parents=True, exist_ok=True)
    groups, hmm, visual, base = load(live, previous)
    bank, encode, basis = prepare(groups, visual, hmm, device)
    val = encode(groups["validation"], supervise=True)
    meta = {
        "base": base,
        "memory": digest(previous / "memory.json"),
        "gpu": torch.cuda.get_device_name(),
        "code": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in [
                "intent_memory",
                "intent_study",
                "intent_policy",
                "context_memory",
            ]
        },
    }
    lock = folder / "locked.json"
    if not lock.exists():
        torch.save(basis.cpu(), folder / "projection.pt")
        runs = []
        for seed in SEEDS:
            for arm in GROUPS:
                run = fit(folder, bank, val, seed, arm, device)
                print(
                    seed,
                    arm,
                    run["epoch"],
                    round(run["seconds"], 2),
                    min(h[1] for h in run["history"]),
                    flush=True,
                )
                runs.append(run)
                save(folder / "progress.json", runs)
        save(
            lock, {**meta, "runs": runs, "projection": digest(folder / "projection.pt")}
        )
    frozen = read(lock)
    if any(meta[k] != frozen[k] for k in meta) or frozen["projection"] != digest(
        folder / "projection.pt"
    ):
        raise ValueError("Incompatible study")
    basis.copy_(
        torch.load(folder / "projection.pt", map_location=device, weights_only=True)
    )
    for split in ["validation", "legacy", "test"]:
        dest = folder / split
        dest.mkdir(exist_ok=True)
        q = encode(groups[split])
        for entry in frozen["runs"]:
            results = predict(folder, bank, q, entry, device)
            np.savez_compressed(dest / "{arm}-{seed}.npz".format(**entry), **results)
        print("Done", split)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("live", "previous", "folder"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    train(args.live, args.previous, args.folder)
