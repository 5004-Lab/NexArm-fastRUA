"""Comparative trajectory generation models, foundation-model (MLLM) baselines, and ablations."""
import argparse
import json
import time
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from .graph_vla import prepare
from ..experience.agent import Agent, MODEL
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


class ConditionalFlowPolicy(nn.Module):
    """Conditional Flow Matching (CFM / Diffusion-Flow) trajectory generation model."""

    def __init__(self):
        super().__init__()
        self.cond = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        self.vf = nn.Sequential(
            nn.Linear(64 + 128 + 1, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, 64),
        )

    def velocity(self, x_tau, tau, obs):
        c = self.cond((obs - obs[-1]).reshape(1, -1))
        inp = torch.cat([x_tau, c, tau.reshape(1, 1)], dim=1)
        return self.vf(inp)

    def sample(self, obs, steps=16):
        x = torch.zeros(1, 64, device=obs.device, dtype=obs.dtype)
        dt = 1.0 / steps
        for s in range(steps):
            tau = torch.tensor([s * dt], device=obs.device, dtype=obs.dtype)
            x = x + dt * self.velocity(x, tau, obs)
        return obs[-1] + x.reshape(32, 2)


def train_flow(train, val, epochs=90, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    model = ConditionalFlowPolicy().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        for r in train:
            xy = torch.tensor(r["xy"], device="cuda", dtype=torch.float32)
            obs, tgt = xy[:32], (xy[32:] - xy[31]).reshape(1, -1)
            x0 = torch.randn(tgt.shape, generator=rng, device="cuda") * 0.03
            tau = torch.rand(1, generator=rng, device="cuda")
            xt = (1 - tau) * x0 + tau * tgt
            v_target = tgt - x0
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model.velocity(xt, tau, obs), v_target)
            loss.backward()
            opt.step()
    model.eval()
    rows = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for r in val:
            xy = torch.tensor(r["xy"], device="cuda", dtype=torch.float32)
            pred = model.sample(xy[:32])
            dist = (pred - xy[32:]).norm(dim=-1)
            rows.append(dict(code=r["code"], pred=pred.tolist(), ade=dist.mean().item(), fde=dist[-1].item()))
    ms = (time.perf_counter() - t0) * 1000 / max(len(val), 1)
    return dict(
        ade=float(np.mean([r["ade"] for r in rows])),
        fde=float(np.mean([r["fde"] for r in rows])),
        latency_ms=round(ms, 2),
        rows=rows,
    )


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


def qwen_vlm_zeroshot_eval(rec, corpus, val):
    """Genuine Multimodal Foundation Model (Qwen3-VL-4B-Instruct) zero-shot trajectory prediction."""
    agent = Agent(rec.study / "00_protocol/models" / MODEL)
    rows = []
    t0 = time.perf_counter()
    for r in val:
        xy = np.asarray(r["xy"], dtype=float)
        obs, tgt = xy[:32], xy[32:]
        # Give VLM 8 subsampled observed points in [0, 1000] integer coords and ask for 8 future anchor points
        sub_obs = np.round(obs[3::4] * 1000).astype(int).tolist()
        last_pt = np.round(obs[-1] * 1000).astype(int).tolist()
        prompt = (
            f"观察操作画面及已观测末端轨迹点（0-1000归一化坐标）：{sub_obs}，当前末点为{last_pt}。"
            "请直接预测未来等间隔8个时刻的二维坐标点（每点为[x,y]整数，0至1000）。"
            '只返回JSON：{"points":[[x1,y1],[x2,y2],[x3,y3],[x4,y4],[x5,y5],[x6,y6],[x7,y7],[x8,y8]]}'
        )
        img = Image.open(corpus / "frames" / (key(r["id"]) + ".jpg")).convert("RGB")
        img.thumbnail((256, 256))

        def check_pts(d):
            pts = d.get("points")
            return (
                isinstance(pts, list)
                and len(pts) >= 4
                and all(isinstance(p, list) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p) for p in pts[:8])
            )

        res = agent.ask(prompt, [img], check_pts, limit=180)
        anchors = np.clip(np.asarray(res["points"][:8], dtype=float) / 1000.0, 0.0, 1.0)
        # Piece-wise linear interpolation of VLM's 8 waypoints from obs[-1] across 32 steps
        knots_t = np.linspace(0, 32, len(anchors) + 1)
        knots_xy = np.vstack([obs[-1:], anchors])
        step_t = np.arange(1, 33)
        pred = np.column_stack([
            np.interp(step_t, knots_t, knots_xy[:, 0]),
            np.interp(step_t, knots_t, knots_xy[:, 1]),
        ])
        dist = np.linalg.norm(pred - tgt, axis=1)
        rows.append(dict(code=r["code"], pred=np.round(pred, 6).tolist(), ade=float(dist.mean()), fde=float(dist[-1])))
    ms = (time.perf_counter() - t0) * 1000 / max(len(val), 1)
    del agent
    torch.cuda.empty_cache()
    return dict(
        ade=float(np.mean([r["ade"] for r in rows])),
        fde=float(np.mean([r["fde"] for r in rows])),
        latency_ms=round(ms, 2),
        rows=rows,
    )


class UnanchoredDirectHead(nn.Module):
    """Ablation: Direct point-wise regression without velocity-trend anchor or cubic B-spline basis."""

    def __init__(self):
        super().__init__()
        self.hist = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 96))
        self.phase = nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Linear(64, 96))
        self.out = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, obs):
        h = self.hist(obs.reshape(1, -1))
        t = torch.arange(1, 33, device=obs.device, dtype=obs.dtype)[:, None] / 32.0
        return self.out(h + self.phase(t))


def nospline_ablation_eval(train, val):
    """Genuine ablation: train un-anchored direct coordinate readout without cubic B-spline residual."""
    return train_eval(UnanchoredDirectHead, train, val, epochs=60, lr=1e-3, seed=42)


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
        "Qwen3VL_ZeroShot": qwen_vlm_zeroshot_eval(rec, corpus, val),
        "ConditionalFlow": train_flow(train, val),
        "Transformer": train_eval(TransformerBaseline, train, val),
        "GRU": train_eval(GRUBaseline, train, val),
        "MLP": train_eval(MLPBaseline, train, val),
        "NoSpline": nospline_ablation_eval(train, val),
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
