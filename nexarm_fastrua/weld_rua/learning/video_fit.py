"""Real teaching-video continuation. No sim tracks, no robot commands."""
import argparse
import math
import os
import random
import time

import numpy as np
import torch
from scipy.interpolate import BSpline
from torch import nn
from torch.nn import functional as F

from ..experience.video_graph import prepare
from ..files import digest, read, save, key
from .fast_rua import FastRUA


def basis():
    knots = np.r_[np.zeros(3), np.linspace(0, 1, 10), np.ones(3)]
    return BSpline(knots, np.eye(12), 3)(np.arange(1, 33) / 32)


class Policy(nn.Module):
    def __init__(self, prior):
        super().__init__()
        for k in ("transition", "duration", "context"):
            self.register_buffer(k, torch.tensor(prior[k], dtype=torch.float32))
        self.register_buffer("basis", torch.tensor(basis(), dtype=torch.float32))
        self.states = nn.Parameter(torch.randn(4, 48) * 0.1)
        self.next = nn.Linear(48, 48)
        self.context_projection = nn.Linear(self.context.shape[1], 48, bias=False)
        self.relation = nn.Sequential(nn.Linear(48, 48), nn.SiLU(), nn.LayerNorm(48))
        self.history = nn.Sequential(
            nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 48), nn.Tanh()
        )
        self.decode = nn.Sequential(nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 22))
        nn.init.normal_(self.decode[-1].weight, std=0.006)
        nn.init.zeros_(self.decode[-1].bias)

    def encode(self):
        state = self.states + F.silu(self.next(self.transition @ self.states))
        return self.relation(
            self.duration @ state + self.context_projection(self.context)
        )

    def retrieve(self, prefix, tokens):
        query = self.history(prefix.flatten())
        weights = F.softmax((tokens @ query) / math.sqrt(tokens.size(1)), dim=0)
        return weights, weights @ tokens

    def forward(self, prefix, h):
        # Endpoint of the observed prefix anchors a piecewise cubic residual.
        t = torch.arange(32, device=h.device, dtype=h.dtype) - 15.5
        velocity = (t @ prefix) / (t @ t)
        base = prefix[-1] + torch.arange(1, 33, device=h.device)[:, None] * velocity
        z = torch.cat([self.history(prefix.flatten()), h.flatten()])
        control = F.pad(self.decode(z).reshape(11, 2), (0, 0, 1, 0))
        return base + self.basis @ control, base, control


def objective(y, target):
    mse = F.smooth_l1_loss(y, target, beta=0.1)
    delta = F.smooth_l1_loss(y.diff(dim=0), target.diff(dim=0), beta=0.05)
    return mse + 0.2 * delta


def scores(y, target):
    distances = torch.linalg.vector_norm(y.detach() - target, dim=1)
    return {"ade": distances.mean().item(), "fde": distances[-1].item()}


def mean(rows, k):
    return float(np.mean([r[k] for r in rows]))


def predictor(policy, net, state, out):
    def predict(r, off=False):
        x = torch.tensor(r["points"], dtype=torch.float32, device="cuda")
        tokens = policy.encode()
        weights, context = policy.retrieve(x[:32], tokens)
        if state["fusion"] == "retrieval":
            tokens = tokens * (1 + weights[:, None])
        prompt = {
            "id": r["id"],
            "instruction": "根据运枪前段画面预测后续平面轨迹。",
            "continuation": state.get("prompt_mode") == "continuation",
        }
        h, _ = net(
            torch.zeros_like(tokens) if off else tokens,
            prompt,
            out / "frames" / (r["id"] + ".jpg"),
            supervise=False,
        )
        if not off and state["fusion"] == "retrieval":
            h = h + context
        y, baseline, control = policy(x[:32], h)
        return y, x[32:], baseline, control

    return predict


@torch.no_grad()
def replay(rec, uid):
    """Verify saved artifacts and recompute validation from the saved adapter on GPU."""
    out = rec.work / "video-runs" / key(uid)
    state = read(out / "progress.json")
    if state["status"] != "complete":
        raise ValueError("训练未完成")
    expected = {
        **state["weights"],
        "prior.json": state["prior_sha256"],
        "graph.json": state["graph_sha256"],
    }
    for name, sha in expected.items():
        if digest(out / name) != sha:
            raise ValueError(f"记录不一致 {name}")
    track = read(out / "tracks.json")
    prior = read(out / "prior.json")
    archived = read(out / "predictions.json")
    head = torch.load(out / "head.pt", map_location="cpu", weights_only=True)
    if (
        head["epoch"] != state["best"]["epoch"]
        or head["version"] != state["version"]
        or head["prior"] != state["prior_sha256"]
        or prior != read(out / "graph.json")["prior"]
    ):
        raise ValueError("检查点或先验不匹配")
    net = FastRUA(rec.base, adapter=out / "adapter")
    if net.sha != state["base_sha256"]:
        raise ValueError("基座不匹配")
    net.bridge.load_state_dict(head["bridge"])
    policy = Policy(prior)
    policy.load_state_dict(head["policy"])
    policy.cuda().eval()
    net.eval()
    predict = predictor(policy, net, state, out)
    reference = {x["id"]: x for x in archived["rows"]}
    residuals = []
    metrics = []
    for r in track:
        if r["split"] != "validation":
            continue
        frame = out / "frames" / (r["id"] + ".jpg")
        if r["id"] in prior["ids"] or digest(frame) != r["frame_sha256"]:
            raise ValueError("验证样本不一致")
        y, target, _, _ = predict(r)
        off = predict(r, True)[0]
        saved = reference.pop(r["id"])
        for prediction, name in [(y, "pred"), (off, "off")]:
            residuals.append(
                float(np.max(np.abs(prediction.cpu().numpy() - np.array(saved[name]))))
            )
        metrics.append(scores(y, target))
    if (
        reference
        or len(metrics) != state["validation_size"]
        or not np.isfinite(residuals).all()
    ):
        raise ValueError("验证结果不完整")
    result = dict(
        id=uid,
        epoch=head["epoch"],
        count=len(metrics),
        max_abs_diff=max(residuals),
        ade=mean(metrics, "ade"),
        fde=mean(metrics, "fde"),
    )
    print(result, flush=True)
    if result["max_abs_diff"] > 1e-4:
        raise ValueError("重算轨迹与记录不符")
    save(out / "replay.json", result)
    return result


def fit(rec, out, state, notify):
    graph, rows = prepare(rec, out, state["version"])
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "validation"]
    if set(graph["prior"]["ids"]) != {r["id"] for r in train}:
        raise ValueError("图谱先验与训练划分不匹配")
    state.update(
        stage="loading",
        counts=graph["counts"],
        graph_sha256=digest(out / "graph.json"),
        prior_sha256=digest(out / "prior.json"),
        steps=len(train) * state["epochs"],
        device=torch.cuda.get_device_name(),
        train_size=len(train),
        validation_size=len(val),
    )
    notify()
    seed = state["seed"]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    torch.set_num_threads(3)
    net = FastRUA(rec.base)
    policy = Policy(read(out / "prior.json")).cuda()
    lora = [p for p in net.net.parameters() if p.requires_grad]
    if not lora:
        raise RuntimeError("LoRA 未加载")
    params = list(policy.parameters()) + list(net.bridge.parameters())
    opt = torch.optim.AdamW(
        [{"params": params, "lr": 0.001}, {"params": lora, "lr": 0.00008}],
        weight_decay=0.001,
    )
    state.update(
        base_sha256=net.sha,
        stage="training",
        lora_parameters=sum(p.numel() for p in lora),
    )
    notify()

    predict = predictor(policy, net, state, out)

    best = math.inf
    for epoch in range(1, state["epochs"] + 1):
        net.train()
        policy.train()
        rng.shuffle(train)
        losses = []
        for i, r in enumerate(train):
            opt.zero_grad(set_to_none=True)
            y, target, _, _ = predict(r)
            loss = objective(y, target)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(params + lora, 1.0, error_if_nonfinite=True)
            if state["step"] == 0:
                state["gradient"] = {
                    k: math.sqrt(
                        sum(
                            float(p.grad.float().square().sum())
                            for p in group
                            if p.grad is not None
                        )
                    )
                    for k, group in [
                        ("lora", lora),
                        ("graph", [policy.states]),
                        ("prefix", net.bridge["prefix"].parameters()),
                    ]
                }
                if not all(v > 0 for v in state["gradient"].values()):
                    raise RuntimeError("图编码器、桥接层或 LoRA 梯度缺失")
            opt.step()
            losses.append(loss.item())
            state.update(
                step=state["step"] + 1, epoch=epoch, batch=i + 1, stage="training"
            )
            state["losses"].append(
                dict(
                    step=state["step"],
                    epoch=epoch,
                    loss=loss.item(),
                    sample=r["code"],
                    grad=float(grad),
                )
            )
            notify()
        state.update(stage="validation")
        notify()
        net.eval()
        policy.eval()
        predictions = []
        with torch.no_grad():
            for r in val:
                y, target, base, control = predict(r)
                off = predict(r, True)[0]
                predictions.append(
                    dict(
                        **r,
                        attention=policy.retrieve(
                            torch.as_tensor(r["points"][:32], device="cuda"),
                            policy.encode(),
                        )[0].tolist()
                        if state["fusion"] == "retrieval"
                        else None,
                        pred=y.tolist(),
                        baseline=base.tolist(),
                        off=off.tolist(),
                        controls=control.tolist(),
                        model=scores(y, target),
                        linear=scores(base, target),
                        zero=scores(off, target),
                        sensitivity=(y - off).norm(dim=1).mean().item(),
                    )
                )
            metrics = {
                method: {
                    k: mean([p[method] for p in predictions], k) for k in ("ade", "fde")
                }
                for method in ("model", "linear", "zero")
            }
            metrics.update(
                epoch=epoch,
                step=state["step"],
                loss=float(np.mean(losses)),
                sensitivity=mean(predictions, "sensitivity"),
            )
            state["history"].append(metrics)
            if metrics["model"]["ade"] < best:
                best = metrics["model"]["ade"]
                state["best"] = metrics
                net.net.save_pretrained(out / "adapter", save_embedding_layers=False)
                torch.save(
                    {
                        "policy": policy.state_dict(),
                        "bridge": net.bridge.state_dict(),
                        "epoch": epoch,
                        "version": state["version"],
                        "prior": state["prior_sha256"],
                    },
                    out / "head.pt",
                )
                save(
                    out / "predictions.json",
                    dict(
                        epoch=epoch,
                        version=state["version"],
                        prior=state["prior_sha256"],
                        tokens=policy.encode().tolist(),
                        rows=predictions,
                    ),
                )
        notify()
        print(epoch, metrics, flush=True)
    state["weights"] = {
        name: digest(out / name)
        for name in ["adapter/adapter_model.safetensors", "head.pt", "predictions.json"]
    }


def run(rec, uid, version, epochs, fusion="retrieval"):
    parent = rec.work / "video-runs"
    out = parent / key(uid)
    out.mkdir(exist_ok=False, parents=True)
    state = dict(
        id=uid,
        fusion=fusion,
        prompt_mode="continuation",
        version=version,
        epochs=epochs,
        epoch=0,
        step=0,
        losses=[],
        history=[],
        status="running",
        stage="graph",
        seed=41,
        started=time.time(),
        pid=os.getpid(),
    )

    def notify():
        state["updated"] = time.time()
        save(out / "progress.json", state)

    notify()
    save(parent / "latest.json", {"id": uid})
    try:
        fit(rec, out, state, notify)
        state.update(stage="done", status="complete")
    except Exception as exc:
        state.update(
            stage="failed", status="error", error=type(exc).__name__ + " · 请检查训练日志"
        )
        raise
    finally:
        notify()


if __name__ == "__main__":
    from ..studio.records import Records

    parser = argparse.ArgumentParser()
    parser.add_argument("uid")
    parser.add_argument("version", nargs="?")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--epochs", default=8, type=int)
    parser.add_argument(
        "--fusion", choices=("prefix", "retrieval"), default="retrieval"
    )
    args = parser.parse_args()
    if args.replay:
        replay(Records(), args.uid)
    elif args.version:
        run(Records(), args.uid, args.version, args.epochs, args.fusion)
    else:
        parser.error("训练需要数据版本")
