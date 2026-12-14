"""Four-step feedback study. Never use a frame inside a forecast block to condition it."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..files import digest, read, save
from .context_memory import CUTS, encode, load, neighbors, norm
from .intent_policy import GROUPS
from .retrieval_policy import SEEDS

TRAIN = np.sort(np.r_[np.arange(32, 61, 2), 33])
EVAL = np.arange(32, 61, 4)


def segments(rows, cuts, visual, hmm, device, *, labels=False):
    q = encode(rows, cuts, visual, hmm, device)
    xy = np.array([r["xy"] for r in rows])
    times = np.array([r["times"] for r in rows])
    i = q["ids"].cpu().numpy()
    j = np.tile(cuts, len(rows))
    if min(j) < 32 or max(j) > 60:
        raise ValueError("Invalid block")
    wh = q["wh"].cpu().numpy()
    rot = q["rot"].cpu().numpy()
    anchor = xy[i, j - 1]
    scale = q["scale"].cpu().numpy()
    dt = np.diff(times[:, :32], axis=1)
    speed = norm(np.diff(xy[:, :32], axis=1)[i] * wh[:, None]) / dt[i]
    slow = np.maximum(0.48 * np.median(speed, axis=1), 1e-4)
    last = xy[i[:, None], j[:, None] + np.arange(-9, 0)]
    span = np.diff(times[i[:, None], j[:, None] + np.arange(-9, 0)], axis=1)
    d = np.diff(last, axis=1) * wh[:, None]
    start = (d[:, -4:].sum(1)[:, None] @ rot)[:, 0]
    features = np.column_stack(
        [
            start / scale[:, None],
            (norm(d) / span <= slow[:, None]),
            (((0.5 - anchor) * wh)[:, None, :] @ rot)[:, 0],
            np.log(slow),
        ]
    )
    fields = {"extra": features, "anchor": anchor}
    if labels:
        idx = i[:, None], j[:, None] + np.arange(-1, 4)
        t = np.diff(times[idx], axis=1)
        delta = np.diff(xy[idx], axis=1) * wh[:, None]
        quiet = norm(delta) / t <= slow[:, None]
        pause = (quiet[:, :-1] & quiet[:, 1:]).any(1)
        disp = (delta @ rot).sum(1)
        turn = (
            ((disp * start).sum(1) < 0)
            & (norm(start) > slow * span[:, -4:].sum(1))
            & (norm(disp) > slow * t.sum(1))
        )
        fields.update(
            y=(delta @ rot).cumsum(1) / scale[:, None, None],
            phase=np.where(pause, 2, np.where(turn, 1, 0)),
            heading=disp / np.maximum(norm(disp)[:, None], 1e-9),
        )
    q.update(
        {
            k: torch.as_tensor(x, dtype=torch.float32, device=device)
            for k, x in fields.items()
        }
    )
    return q


def prepare(bank, q):
    neighbors(bank, q, bank["motion"].device)
    x = bank["extra"]
    q["inputs"] = torch.cat(
        [
            q["x"],
            q["state"],
            ((q["extra"] - x.mean(0)) / x.std(0).clamp_min(0.02)).clamp(-4, 4),
        ],
        1,
    )
    return q


def feed(q, bank, arm, seed):
    keys = q["match"]
    if arm == "shuffled":
        g = torch.Generator().manual_seed(seed)
        shifts = torch.randint(1, len(TRAIN), (len(bank["visual"]),), generator=g).to(
            keys.device
        )
        keys = keys // len(TRAIN) * len(TRAIN) + (
            keys + shifts[keys // len(TRAIN)]
        ) % len(TRAIN)
    return (
        q["inputs"],
        q["scores"],
        bank["y"][keys].clamp(-6, 6),
        F.one_hot(bank["phase"][keys].long(), 3).float(),
        bank["heading"][keys],
    )


class Feedback(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, 72),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(72, 48),
            nn.SiLU(),
        )
        self.intent = nn.Linear(48, 5)
        self.rank = nn.Sequential(nn.Linear(4, 12), nn.SiLU(), nn.Linear(12, 1))
        self.route = nn.Linear(48 + 5, 5)
        self.expert = nn.Linear(48, 24)
        self.scale = nn.Linear(48, 2)
        self.register_buffer("step", torch.arange(1, 5).float()[None, :, None] / 4)

    def forward(self, x, cost, xy, ev, vec, *, arm):
        z = self.net(x)
        plan = self.intent(z)
        active = arm != "noIntent"
        timed = arm not in ("noIntent", "noTiming")
        similarity = self.rank(cost).squeeze(-1) - 2 * cost[:, :, 0]
        similarity = (
            similarity
            + active * (plan[:, None, :2].tanh() * vec).sum(2)
            + timed * (plan[:, None, 2:].softmax(-1) * ev).sum(2)
        )
        w = similarity.softmax(1) * float(arm != "none")
        evidence = (w[:, :, None] * torch.cat([vec, ev], 2)).sum(1)
        route = self.route(torch.cat([z, evidence], 1)) + plan + evidence
        head = route[:, :2]
        prob = route[:, 2:].softmax(1)
        paths = self.expert(z).view(-1, 3, 4, 2)
        gates = self.scale(z).sigmoid()
        guided = active * self.step * head[:, None] * gates[:, None, :1]
        memory = (w[:, :, None, None] * xy).sum(1)
        residual = (paths * prob[:, :, None, None]).sum(1) if timed else paths.mean(1)
        pred = guided + residual + memory * gates[:, None, 1:]
        return pred, route, paths


def value(output, gt, ev, heading, weight, arm):
    pred, route, paths = output
    err = (pred - gt).norm(dim=2)
    loss = err.mean(1) + 0.35 * err[:, -1]
    if arm != "noExtent":
        loss = loss + 0.23 * (pred.norm(dim=2).amax(1) - gt.norm(dim=2).amax(1)).abs()
    cost = (weight * loss).mean()
    if arm != "noIntent":
        cost = cost + 0.35 * F.mse_loss(route[:, :2], heading)
    if arm not in ("noTiming", "noIntent"):
        chosen = paths[torch.arange(len(paths), device=paths.device), ev.long()]
        cost = (
            cost
            + 0.35 * F.cross_entropy(route[:, 2:], ev.long())
            + 0.12 * F.smooth_l1_loss(chosen, gt)
        )
    return cost


def decode(pred, q):
    return (
        q["start"][:, None]
        + (pred @ q["rot"].transpose(1, 2))
        * q["scale"][:, None, None]
        / q["wh"][:, None]
    )


def fit(folder, bank, val, seed, arm):
    now = time.time()
    torch.manual_seed(seed)
    model = Feedback(bank["inputs"].size(1)).to(bank["inputs"].device)
    train = feed(bank, bank, arm, seed)
    valid = feed(val, bank, arm, seed)
    target = decode(val["y"], val)
    weight = (bank["scale"] / 0.01).clamp(0.2, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 14, eta_min=0.0001)
    best = np.inf
    history = []
    path = folder / f"{arm}-{seed}.pt"
    for ep in range(14):
        model.train()
        losses = []
        for idx in torch.randperm(len(weight), device=weight.device).split(768):
            output = model(*(x[idx] for x in train), arm=arm)
            loss = value(
                output,
                bank["y"][idx],
                bank["phase"][idx],
                bank["heading"][idx],
                weight[idx],
                arm,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            losses.append(loss.detach())
        sched.step()
        model.eval()
        with torch.no_grad():
            p = decode(model(*valid, arm=arm)[0], val)
            d = (p - target).norm(dim=2)
            metric = (d.mean() + 0.35 * d[:, -1].mean()).item()
        history.append([torch.stack(losses).mean().item(), metric])
        if metric < best:
            chosen = ep + 1
            torch.save(model.state_dict(), path)
            best = metric
    return {
        "arm": arm,
        "seed": seed,
        "epoch": chosen,
        "history": history,
        "sha256": digest(path),
        "seconds": time.time() - now,
    }


def study(live, previous, folder):
    groups, hmm, visual, base = load(live, previous)
    device = "cuda"
    if len(TRAIN) != len(CUTS):
        raise ValueError("Donor grouping")
    bank = segments(groups["train"], TRAIN, visual, hmm, device, labels=True)
    prepare(bank, bank)

    def query(split, labels=False):
        return prepare(
            bank, segments(groups[split], EVAL, visual, hmm, device, labels=labels)
        )

    folder.mkdir(exist_ok=True, parents=True)
    lock = folder / "locked.json"
    meta = {
        "base": base,
        "sha256": digest(Path(__file__)),
        "gpu": torch.cuda.get_device_name(),
    }
    if not lock.exists():
        runs = []
        val = query("validation", True)
        for seed in SEEDS:
            for arm in GROUPS:
                run = fit(folder, bank, val, seed, arm)
                runs.append(run)
                print(seed, arm, run["epoch"], round(run["seconds"], 2), flush=True)
        save(lock, dict(**meta, runs=runs))
    frozen = read(lock)
    if any(frozen[k] != v for k, v in meta.items()):
        raise ValueError("Study changed")
    with torch.no_grad():
        for split in ("validation", "legacy", "test"):
            q = query(split)
            dest = folder / split
            dest.mkdir(exist_ok=True)
            for entry in frozen["runs"]:
                arm, seed = entry["arm"], entry["seed"]
                path = folder / f"{arm}-{seed}.pt"
                if digest(path) != entry["sha256"]:
                    raise ValueError("Changed weights")
                model = Feedback(bank["inputs"].size(1)).to(device)
                model.load_state_dict(
                    torch.load(path, map_location=device, weights_only=True)
                )
                model.eval()
                out, route, _ = model(*feed(q, bank, arm, seed), arm=arm)
                directory = (route[:, None, :2] @ q["rot"].transpose(1, 2)).view(
                    -1, 8, 2
                )
                np.savez_compressed(
                    dest / f"{arm}-{seed}.npz",
                    xy=decode(out, q).reshape(-1, 32, 2).cpu().numpy(),
                    states=route[:, 2:].softmax(1).reshape(-1, 8, 3).cpu().numpy(),
                    direction=directory.cpu().numpy(),
                )
            print("Done", split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("live", "previous", "folder"):
        parser.add_argument(k, type=Path)
    study(**vars(parser.parse_args()))
