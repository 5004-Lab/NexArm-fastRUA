"""Frozen-input benchmarks on the same time grid. Outputs are normalized image positions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..files import digest, read, save
from .context_memory import load, norm
from .retrieval_policy import SEEDS

SHA = "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42"
SPLITS = ("validation", "test", "legacy")


def windows(x, h, training=False):
    if h not in (4, 32):
        raise ValueError("Unknown horizon")
    c = np.arange(32, 65 - h, 1 if training else h)
    inputs = x[:, c[:, None] + np.arange(-32, 0)].reshape(-1, 32, 2)
    targets = x[:, c[:, None] + np.arange(h)].reshape(-1, h, 2)
    return inputs, targets


def kalman(x, h, q):
    """Constant velocity state per axis, unit time, process/measurement variance ratio q."""
    a = np.array([[1.0, 1.0], [0.0, 1.0]])
    noise = np.array([[0.25, 0.5], [0.5, 1.0]]) * q
    state = np.stack([x[:, 0], np.zeros_like(x[:, 0])], 1)
    cov = np.eye(2)
    for k in range(1, 32):
        state = a @ state
        cov = a @ cov @ a.T + noise
        gain = cov[:, 0] / (cov[0, 0] + 1)
        state = state + gain[None, :, None] * (x[:, k : k + 1] - state[:, :1])
        cov -= gain[:, None] * cov[:1]
    return state[:, :1] + np.arange(1, h + 1)[None, :, None] * state[:, 1:]


class DecomposedLinear(nn.Module):
    """Shared-channel DLinear with a 25-sample moving average."""

    def __init__(self, h):
        super().__init__()
        self.trend = nn.Linear(32, h)
        self.cycle = nn.Linear(32, h)
        for layer in (self.trend, self.cycle):
            nn.init.constant_(layer.weight, 1 / 32)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = x.transpose(1, 2)
        trend = F.avg_pool1d(F.pad(x, (12, 12), mode="replicate"), 25, stride=1)
        return (self.trend(trend) + self.cycle(x - trend)).transpose(1, 2)


class PatchEncoder(nn.Module):
    """Compact channel-independent PatchTST reproduction for 32-step contexts."""

    def __init__(self, h):
        super().__init__()
        self.embed = nn.Linear(8, 32)
        self.pos = nn.Parameter(0.02 * torch.randn(1, 8, 32))
        layer = nn.TransformerEncoderLayer(
            32, 4, 96, 0.1, "gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.readout = nn.Sequential(
            nn.LayerNorm(32), nn.Flatten(), nn.Linear(8 * 32, h)
        )

    def forward(self, x):
        a = x.transpose(1, 2).reshape(-1, 32)
        a = F.pad(a, (0, 4), mode="replicate").unfold(1, 8, 4)
        return (
            self.readout(self.blocks(self.embed(a) + self.pos))
            .view(len(x), 2, -1)
            .transpose(1, 2)
        )


def scale(x):
    return x.mean(1, keepdim=True), x.std(1, unbiased=False, keepdim=True).clamp_min(
        0.0005
    )


def forecast(model, x):
    mean, sd = scale(x)
    return model((x - mean) / sd) * sd + mean


def fit(root, h, arm, inputs, validation, seed):
    torch.manual_seed(seed)
    model = {"linear": DecomposedLinear, "patch": PatchEncoder}[arm](h).cuda()
    lr = 0.009 if arm == "linear" else 0.002
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 36)
    x, y = inputs
    v, actual = validation
    best = np.inf
    log = []
    path = root / f"{arm}-{h}-{seed}.pt"
    for ep in range(36):
        losses = []
        model.train()
        for idx in torch.randperm(len(x), device=x.device).split(384):
            p = forecast(model, x[idx])
            # Same normalized image-plane objective for both supervised baselines.
            loss = (p - y[idx]).norm(dim=2).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            losses.append(loss.detach())
        schedule.step()
        model.eval()
        with torch.no_grad():
            err = (forecast(model, v) - actual).norm(dim=2).mean().item()
        log.append([torch.stack(losses).mean().item(), err])
        if err < best:
            best = err
            chosen = ep + 1
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model, {
        "seed": seed,
        "arm": arm,
        "h": h,
        "epoch": chosen,
        "history": log,
        "sha256": digest(path),
    }


def chronos(net, queries, h):
    with torch.inference_mode():
        forecasts = net.predict(
            torch.from_numpy(queries.transpose(0, 2, 1).copy()).float(),
            prediction_length=h,
            cross_learning=False,
            batch_size=64,
        )
        p = torch.stack(forecasts).cpu()
    if p.shape != (len(queries), 2, len(net.quantiles), h):
        raise ValueError("Chronos input groups")
    return p[:, :, net.quantiles.index(0.5)].transpose(1, 2).numpy()


def run(live, intent, out):
    from chronos import Chronos2Pipeline

    model_dir = out / "external/chronos-2"
    if digest(model_dir / "model.safetensors") != SHA:
        raise ValueError("Wrong Chronos checkpoint")
    groups, _, _, base = load(live, intent.parent / "teaching-context-02")
    x = {k: np.array([r["xy"] for r in rows]) for k, rows in groups.items()}
    setup = {
        "sha256": SHA,
        "base": base,
        "gpu": torch.cuda.get_device_name(),
        "runs": [],
        "kalman": {},
        "script": digest(Path(__file__)),
        "order": {},
    }
    for split in SPLITS:
        refs = read(intent / "public" / f"{split}.json")["references"]
        for r, t in zip(groups[split], refs, strict=True):
            if (
                r["code"] != t["code"]
                or r["xy"] != t["xy"]
                or r["sha256"] != t["source"]
            ):
                raise ValueError("Frozen references differ")
        setup["order"][split] = [r["code"] for r in refs]
    net = Chronos2Pipeline.from_pretrained(
        model_dir, device_map="cuda", local_files_only=True
    )

    def tensors(pair):
        return tuple(torch.tensor(x, dtype=torch.float32, device="cuda") for x in pair)

    for h in (32, 4):
        windows_h = {k: windows(x[k], h) for k in SPLITS}
        v, actual = windows_h["validation"]
        q = min(
            np.logspace(-6, 3, 19), key=lambda q: norm(kalman(v, h, q) - actual).mean()
        )
        setup["kalman"][str(h)] = float(q)
        for split, (samples, _) in windows_h.items():
            for name, p in [
                ("kalman", kalman(samples, h, q)),
                ("chronos", chronos(net, samples, h)),
            ]:
                if not np.isfinite(p).all():
                    raise ValueError(name)
                np.save(out / f"{name}-{h}-{split}.npy", p.reshape(-1, 32, 2))
            print(h, split, "zero shot done", flush=True)
        train = tensors(windows(x["train"], h, True))
        valid = tensors(windows_h["validation"])
        for arm in ["linear", "patch"]:
            for seed in SEEDS:
                model, entry = fit(out, h, arm, train, valid, seed)
                setup["runs"].append(entry)
                print(h, arm, seed, entry["epoch"], flush=True)
                with torch.inference_mode():
                    for split, (samples, _) in windows_h.items():
                        y = forecast(
                            model,
                            torch.tensor(samples, dtype=torch.float32, device="cuda"),
                        )
                        np.save(
                            out / f"{arm}-{h}-{split}-{seed}.npy",
                            y.cpu().numpy().reshape(-1, 32, 2),
                        )
    save(out / "baselines.json", setup)
    print("Benchmarks finished")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("live", "intent", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
