"""Comparative trajectory generation baselines on the exact same train/val split."""
import argparse
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .graph_vla import prepare
from ..files import key, read, save
from ..studio.records import Records


class MLPBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 64)
        )
        nn.init.normal_(self.net[-1].weight, std=0.005)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs):
        rel = (obs - obs[-1]).reshape(1, -1)
        return obs[-1] + self.net(rel).reshape(32, 2)


class GRUBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.GRU(2, 64, num_layers=2, batch_first=True)
        self.dec = nn.GRU(2, 64, num_layers=2, batch_first=True)
        self.head = nn.Linear(64, 2)

    def forward(self, obs):
        rel = (obs - obs[-1]).unsqueeze(0)
        _, h = self.enc(rel)
        inp = torch.zeros(1, 1, 2, device=obs.device, dtype=obs.dtype)
        preds = []
        for _ in range(32):
            out, h = self.dec(inp, h)
            step = self.head(out)
            preds.append(step)
            inp = step
        return obs[-1] + torch.cat(preds, dim=1).squeeze(0)


class TransformerBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(3, 64)
        self.q_proj = nn.Linear(1, 64)
        layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, batch_first=True)
        self.tr = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(64, 2)

    def forward(self, obs):
        t_hist = (torch.arange(1, 33, device=obs.device, dtype=obs.dtype)[:, None] / 32) - 1
        t_fut = torch.arange(1, 33, device=obs.device, dtype=obs.dtype)[:, None] / 32
        src = torch.cat(
            [self.in_proj(torch.cat([obs - obs[-1], t_hist], dim=1)), self.q_proj(t_fut)], dim=0
        ).unsqueeze(0)
        out = self.tr(src)[0, 32:]
        return obs[-1] + self.head(out)


def train_eval(cls, train, val, epochs=60, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    model = cls().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        for r in train:
            xy = torch.tensor(r["xy"], device="cuda", dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            pred = model(xy[:32])
            loss = F.mse_loss(pred, xy[32:]) + 0.1 * F.smooth_l1_loss(
                pred.diff(dim=0), xy[32:].diff(dim=0), beta=0.05
            )
            loss.backward()
            opt.step()
    model.eval()
    rows = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for r in val:
            xy = torch.tensor(r["xy"], device="cuda", dtype=torch.float32)
            pred = model(xy[:32])
            dist = (pred - xy[32:]).norm(dim=-1)
            rows.append(dict(code=r["code"], pred=pred.tolist(), ade=dist.mean().item(), fde=dist[-1].item()))
    ms = (time.perf_counter() - t0) * 1000 / max(len(val), 1)
    return dict(
        ade=float(np.mean([r["ade"] for r in rows])),
        fde=float(np.mean([r["fde"] for r in rows])),
        latency_ms=round(ms, 2),
        rows=rows,
    )


def linear_eval(val):
    rows = []
    t = np.arange(32) - 15.5
    for r in val:
        xy = np.asarray(r["xy"], dtype=float)
        obs, tgt = xy[:32], xy[32:]
        vel = (t @ obs) / (t @ t)
        pred = obs[-1] + np.arange(1, 33)[:, None] * vel
        dist = np.linalg.norm(pred - tgt, axis=1)
        rows.append(dict(code=r["code"], pred=pred.tolist(), ade=float(dist.mean()), fde=float(dist[-1])))
    return dict(
        ade=float(np.mean([r["ade"] for r in rows])),
        fde=float(np.mean([r["fde"] for r in rows])),
        latency_ms=0.05,
        rows=rows,
    )


def run(rec, agent_id, policy_id):
    corpus = rec.work / "agent-runs" / key(agent_id)
    out = rec.work / "policy-runs" / key(policy_id)
    train, val, _ = prepare(corpus)
    results = {
        "Transformer": train_eval(TransformerBaseline, train, val),
        "GRU": train_eval(GRUBaseline, train, val),
        "MLP": train_eval(MLPBaseline, train, val),
        "Linear": linear_eval(val),
    }
    save(out / "benchmarks.json", results)
    print({k: (round(v["ade"], 5), round(v["fde"], 5)) for k, v in results.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("agent")
    p.add_argument("policy")
    a = p.parse_args()
    run(Records(), a.agent, a.policy)
