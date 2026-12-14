"""Three paired CUDA retrainings using the same frozen multimodal features."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..files import digest, key, read, save
from ..studio.records import Records
from .fast_rua import check_base
from .state_retrieval import ARMS, Memory, metrics, permute, physical, prefix

EPOCHS = 20
SEEDS = (17, 29, 42, 73, 101)
BATCH = 5


class Adapter(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.fixed = linear
        self.down = nn.Linear(linear.in_features, 8, bias=False)
        self.up = nn.Linear(8, linear.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.fixed(x) + 2 * self.up(self.down(x.float())).to(x.dtype)


def last_block(base):
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    cfg = AutoConfig.from_pretrained(base, local_files_only=True).text_config
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        block = Qwen3_5DecoderLayer(cfg, 31)
    name = "model.language_model.layers.31."
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as f:
        # safetensors.safe_open exposes keys() but is not iterable.
        names = f.keys()
        params = {k[len(name) :]: f.get_tensor(k) for k in names if k.startswith(name)}
    block.load_state_dict(params, strict=True, assign=True)
    block.requires_grad_(False)
    return block.to(device="cuda", dtype=torch.bfloat16), Qwen3_5TextRotaryEmbedding(
        cfg
    ).cuda()


class Policy(nn.Module):
    def __init__(self, base, n_features):
        super().__init__()
        block, self.rope = last_block(base)
        block.self_attn.q_proj = Adapter(block.self_attn.q_proj)
        block.self_attn.v_proj = Adapter(block.self_attn.v_proj)
        self.block = block
        self.graph = nn.Sequential(
            nn.Linear(n_features, 64), nn.GELU(), nn.Linear(64, 2560)
        )
        self.history = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, 2560))
        self.state = nn.Sequential(nn.Linear(72, 96), nn.GELU(), nn.Linear(96, 64))
        self.query = nn.Sequential(nn.Linear(83, 128), nn.GELU(), nn.Linear(128, 2560))
        self.out = nn.Sequential(
            nn.LayerNorm(2560), nn.Linear(2560, 96), nn.GELU(), nn.Linear(96, 3)
        )
        t = torch.arange(1, 33).float()[:, None] / 32
        freq = 2 * math.pi * t * torch.arange(1, 9).float()
        self.register_buffer(
            "phase", torch.cat([t, torch.sin(freq), torch.cos(freq)], 1)
        )

    def forward(self, visual, x, stat, g, guide):
        # Three ordered graph slots, 32 measured positions, 32 parallel queries.
        b = len(x)
        hist = self.history(
            torch.cat(
                [
                    x,
                    F.pad(x.diff(dim=1), (0, 0, 1, 0)),
                    self.phase[None, :, :1].expand(b, -1, -1),
                ],
                -1,
            )
        )
        code = self.state(torch.cat([x.flatten(1), stat], 1))
        query = self.query(
            torch.cat(
                [
                    code[:, None].expand(-1, 32, -1),
                    self.phase[None].expand(b, -1, -1),
                    guide,
                ],
                -1,
            )
        )
        graph = self.graph(g) * g[:, :, -1:] * 3
        tokens = torch.cat(
            [
                visual,
                graph.to(visual.dtype),
                hist.to(visual.dtype),
                query.to(visual.dtype),
            ],
            1,
        )
        ids = torch.arange(tokens.size(1), device=x.device)[None].expand(b, -1)
        z = self.block(
            tokens,
            position_embeddings=self.rope(tokens, ids),
            position_ids=ids,
            use_cache=False,
        )
        out = self.out(z[:, -32:].float())
        return out[:, :, :2] + torch.sigmoid(out[:, :, 2:]) * guide


def record(query, hidden, stats):
    f = query["frame"]
    local = f["local"] / f["scale"]
    center, spread = stats
    z = (query["stat"] - center) / spread
    return [
        hidden,
        *[
            torch.as_tensor(a, dtype=torch.float32)
            for a in (local, z, query["graph"], query["guide"])
        ],
    ]


def restore(pred, f):
    return f["last"] + (pred * f["scale"]) @ f["rotation"].T / f["wh"]


def batch(rows, mem, visual, arm, seed, train):
    data = []
    traces = []
    frames = []
    for row in rows:
        obs = prefix(row)
        q = mem.query(obs, arm, seed)
        f = q["frame"]
        args = record(q, visual[row["code"]], (mem.keys.mean(0), mem.spread))
        if train:
            y = (
                ((np.array(row["xy"][32:]) - f["last"]) * f["wh"])
                @ f["rotation"]
                / f["scale"]
            )
            limit = f["dwell"] * np.diff(row["times"][31:]) / f["scale"]
            args.extend(
                [
                    torch.tensor(y, dtype=torch.float32),
                    torch.tensor(limit, dtype=torch.float32),
                ]
            )
        data.append(args)
        traces.append(q["trace"])
        frames.append(f)
    return [torch.stack(v).cuda() for v in zip(*data, strict=True)], frames, traces


def proxy(x, limit):
    # Smooth proxies for detrended amplitude, lateral spectrum and low speed.
    signal = F.pad(x[:, :, 1], (1, 0))
    t = torch.linspace(-1, 1, signal.size(1), device=x.device)
    detrend = (
        signal - signal.mean(1, keepdim=True) - (signal @ t)[:, None] * t / (t @ t)
    )
    power = torch.fft.rfft(detrend, n=64).abs()[:, 1:] / math.sqrt(33)
    steps = F.pad(x, (0, 0, 1, 0)).diff(dim=1).norm(dim=-1)
    slow = torch.sigmoid((limit - steps) / (limit * 0.25 + 0.02))
    return detrend.std(dim=1), power, slow


def loss_fn(pred, y, limit):
    amp, spec, dwell = proxy(pred, limit)
    a, s, d = proxy(y, limit)
    e = (pred - y).norm(dim=-1)
    pos = 0.8 * e.mean() + 0.2 * e[:, -1].mean()
    return (
        pos
        + 0.38 * F.l1_loss(amp, a)
        + 0.4 * F.l1_loss(spec, s)
        + 0.24 * F.l1_loss(dwell.mean(1), d.mean(1))
        + 0.05 * F.l1_loss(dwell, d)
    )


def train_arm(base, train, val, mem, visual, arm, seed, dest):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Policy(base, mem.features.shape[1] + 1).cuda()
    pars = {k: p for k, p in net.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for k, p in pars.items() if k.startswith("block.")],
                "lr": 0.0001,
            },
            {
                "params": [p for k, p in pars.items() if not k.startswith("block.")],
                "lr": 0.0004,
            },
        ],
        weight_decay=0.01,
    )
    data, _, _ = batch(train, mem, visual, arm, seed, True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=EPOCHS, eta_min=2e-5
    )
    losses = []
    for _ in range(EPOCHS):
        total = 0.0
        order = rng.permutation(len(train))
        for i in range(0, len(order), BATCH):
            idx = torch.as_tensor(order[i : i + BATCH], device="cuda")
            *args, y, threshold = [x[idx] for x in data]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(*args), y, threshold)
            loss.backward()
            nn.utils.clip_grad_norm_(list(pars.values()), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(idx)
        schedule.step()
        losses.append(total / len(train))
    # Fixed budget. No validation data is used to select weights or a seed.
    net.eval()
    checkpoint = dest / f"{arm}-{seed}.pt"
    torch.save({k: p.detach().cpu() for k, p in pars.items()}, checkpoint)
    with torch.no_grad():
        params, frames, traces = batch(val, mem, visual, arm, seed, False)
        pred = net(*params).cpu().numpy()
        neutral = (
            net(*params[:3], torch.zeros_like(params[3]), torch.zeros_like(params[4]))
            .cpu()
            .numpy()
        )
        if arm == "none" and not np.array_equal(pred, neutral):
            raise RuntimeError("No-graph predictions changed")
    result = []
    for r, y, z, f, trace in zip(val, pred, neutral, frames, traces, strict=True):
        path = restore(y, f)
        off = restore(z, f)
        result.append(
            {
                "code": r["code"],
                "pred": path.tolist(),
                "metrics": metrics(r, path),
                "style": physical(r, path),
                "retrieved": trace,
                "masked": metrics(r, off),
                "response": float(np.linalg.norm(path - off, axis=1).mean()),
            }
        )
    return {
        "arm": arm,
        "seed": seed,
        "losses": losses,
        "rows": result,
        "checkpoint": digest(checkpoint),
        "parameters": sum(p.numel() for p in pars.values()),
    }


def run(folder, corpus, base, rhythm=False):
    cache = torch.load(folder / "frozen.pt", map_location="cpu", weights_only=True)
    graph = read(corpus / "graph.json")
    if (
        cache["graph"] != digest(corpus / "graph.json")
        or cache["base"] != check_base(base)
        or digest(corpus / "prior.json") != graph["prior_sha256"]
        or graph["id"] != corpus.name
    ):
        raise ValueError("Version mismatch")
    visual = dict(zip(cache["codes"], cache["hidden"], strict=True))
    train = [r for r in graph["rows"] if r["split"] == "train"]
    val = [r for r in graph["rows"] if r["split"] == "validation"]
    if (
        set(visual) != {r["code"] for r in train + val}
        or len(visual) != len(train + val)
        or {r["sha256"] for r in train} & {r["sha256"] for r in val}
    ):
        raise ValueError("Source leakage or missing features")
    mem = Memory(train, read(corpus / "prior.json"), graph["kinetic"], rhythm=rhythm)
    summary = {
        "schema": "retrieval-v2" if rhythm else "retrieval-v1",
        "corpus": corpus.name,
        "graph": cache["graph"],
        "base": cache["base"],
        "gpu": torch.cuda.get_device_name(),
        "train": len(train),
        "validation": len(val),
        "trainSources": len(set(mem.sources)),
        "seeds": list(SEEDS),
        "epochs": EPOCHS,
        "batch": BATCH,
        "references": [
            {
                "code": r["code"],
                "source": r["sha256"],
                "xy": r["xy"],
                "times": r["times"],
                "style": physical(r, r["xy"][32:]),
                "query": mem.query(prefix(r), "real", 0).get("rhythm"),
            }
            for r in val
        ],
        "started": time.time(),
        "runs": [],
    }
    for seed in SEEDS:
        for arm in ARMS:
            start = time.time()
            entry = train_arm(base, train, val, mem, visual, arm, seed, folder)
            entry["seconds"] = time.time() - start
            if arm == "shuffled":
                entry["assignment"] = dict(
                    zip(
                        mem.codes,
                        [mem.codes[j] for j in permute(mem.sources, seed)],
                        strict=True,
                    )
                )
            summary["runs"].append(entry)
            save(folder / "progress.json", summary)
            print(
                arm,
                seed,
                entry["seconds"],
                entry["losses"][-1],
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    summary["finished"] = time.time()
    save(folder / "results.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("agent")
    cli.add_argument("output", type=Path)
    cli.add_argument("--rhythm", action="store_true")
    args = cli.parse_args()
    rec = Records()
    run(args.output, rec.work / "agent-runs" / key(args.agent), rec.base, args.rhythm)
