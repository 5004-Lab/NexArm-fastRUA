"""Fast-RUA joint-attention continuation on video-plane point tracks. Supports a stateless 32-point prefix for streaming inference."""
import argparse
import os
import random
import time
from pathlib import Path

from scipy.interpolate import BSpline
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .fast_rua import FastRUA
from ..files import key, read, save, digest
from ..studio.records import Records
from ..experience.semantic_graph import knowledge
from ..experience.kinematics import codebook


def spline_basis():
    knots = np.r_[np.zeros(3), np.linspace(0, 1, 10), np.ones(3)]
    return BSpline(knots, np.eye(12), 3)(np.arange(1, 33) / 32)


def serialize(graph, omit=()):
    """Linearize actual directed paths. Never feed validation labels or the query clip's path."""
    names = {node["id"]: node["name"] for node in graph["nodes"]}
    paths = {}
    for edge in graph["edges"]:
        if edge["split"] != "train":
            raise ValueError("非训练图")
        if edge["code"] in omit:
            continue
        paths.setdefault(edge["code"], {})[edge["relation"]] = names[edge["target"]]
    if graph.get("schema") == "skill-topology-v2":
        return "\n".join(
            "｜".join(
                p[k].replace("※", "").replace("\n", " ")
                for k in ("手法归属", "处于", "体现", "涉及", "意图假设")
            )
            + "\n※"
            for p in paths.values()
        )
    return "\n".join(
        "｜".join(p[k] for k in ("复核", "处于", "体现", "意图假设")) for p in paths.values()
    )


def prepare(out):
    manifest = read(out / "status.json")
    if (
        manifest["stage"] != "ready"
        or digest(out / "graph.json") != manifest["graph_sha256"]
    ):
        raise ValueError("图版本不符")
    g = read(out / "graph.json")
    train = [r for r in g["rows"] if r["split"] == "train"]
    val = [r for r in g["rows"] if r["split"] == "validation"]
    if (
        not train
        or not val
        or {r["sha256"] for r in train} & {r["sha256"] for r in val}
    ):
        raise ValueError("原片泄漏")
    prior = read(out / "prior.json")
    if prior != knowledge(train) or digest(out / "prior.json") != g["prior_sha256"]:
        raise ValueError("训练图不符")
    for r in train + val:
        if digest(out / "frames" / (key(r["id"]) + ".jpg")) != r["frame_sha256"]:
            raise ValueError("帧摘要不符")
    return train, val, prior


class ActionQueries(nn.Module):
    """Experience-modulated fast-slow continuous trajectory decoder:
    Slow experience stream reads graph-conditioned hidden states from the 4B backbone;
    Fast kinematic anchor provides damped velocity trend, jointly decoding a C^2 cubic B-spline residual."""

    def __init__(self, d=2560):
        super().__init__()
        self.history = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, d))
        self.time = nn.Sequential(nn.Linear(1, 128), nn.GELU(), nn.Linear(128, d))
        self.out = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 96), nn.GELU(), nn.Linear(96, 2)
        )
        nn.init.normal_(self.out[-1].weight, std=0.004)
        nn.init.zeros_(self.out[-1].bias)
        self.spline_ctrl = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 22)
        )
        nn.init.normal_(self.spline_ctrl[-1].weight, std=0.004)
        nn.init.zeros_(self.spline_ctrl[-1].bias)
        self.register_buffer("basis", torch.tensor(spline_basis(), dtype=torch.float32))
        self.topology = nn.Sequential(nn.Linear(24, 128), nn.GELU(), nn.Linear(128, d))

    def tokens(self, observed):
        t = (
            torch.arange(1, 33, device=observed.device, dtype=observed.dtype)[:, None]
            / 32
        )
        history = self.history(torch.cat([observed - observed[-1], t - 1], dim=1))
        return torch.cat([history, self.time(t)], dim=0)

    def decode(self, observed, h, desc=None):
        t = torch.arange(32, device=observed.device, dtype=observed.dtype) - 15.5
        vel = (t @ observed) / (t @ t)
        damp = torch.exp(-0.08 * torch.arange(1, 33, device=observed.device, dtype=observed.dtype))[:, None]
        anchor = observed[-1] + torch.arange(1, 33, device=observed.device, dtype=observed.dtype)[:, None] * vel * damp * 0.32
        ctrl = F.pad(self.spline_ctrl(h.float().mean(dim=0)).reshape(11, 2), (0, 0, 1, 0))
        return anchor + self.basis @ ctrl + 0.22 * self.out(h.float())


class JointPolicy:
    def __init__(self, rec, corpus, prior, adapter=None, control=False):
        self.control = control
        self.rua = FastRUA(rec.base, adapter=adapter)
        # Reuse the verified loader and adapters, not the old prefix bridge.
        del self.rua.bridge
        self.head = ActionQueries().cuda()
        self.corpus = corpus
        self.prior = prior
        self.inputs = {}

    def encode(self, r, off, image=None):
        from PIL import Image

        proc = self.rua.processor
        prompt = serialize(self.prior, {r["code"]})
        if off:
            prompt = ""
        text = "技能路径（手法｜情境｜动作｜工艺边界｜意图假设）\n" + prompt + "\n结合图像与给出的前段观测，预测后续平面运枪轨迹。"
        im = (
            image.convert("RGB")
            if image is not None
            else Image.open(self.corpus / "frames" / (r["id"] + ".jpg")).convert("RGB")
        )
        im.thumbnail((224, 224))
        data = proc.apply_chat_template(
            [
                dict(
                    role="user",
                    content=[
                        dict(type="image", image=im),
                        dict(type="text", text=text),
                    ],
                )
            ],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )
        for k in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if k in data:
                value = {
                    "input_ids": proc.tokenizer.pad_token_id,
                    "attention_mask": 1,
                    "mm_token_type_ids": 0,
                }[k]
                data[k] = F.pad(data[k], (0, 64), value=value)
        inputs = {
            k: v.to("cuda", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
            for k, v in data.items()
            if torch.is_tensor(v)
        }

        positions = desc = None
        if not off:
            (marker,) = proc.tokenizer.encode("※", add_special_tokens=False)
            positions = torch.where(inputs["input_ids"][0] == marker)[0]
            desc = torch.as_tensor(codebook(self.prior, {r["code"]}), device="cuda")
            if len(positions) != len(desc):
                raise ValueError("路径锚点数量与拓扑向量不符")
        return inputs, positions, desc

    def __call__(self, r, observed, off=False, image=None, semantic_only=False):
        off = off or self.control
        if image is None:
            tag = (r["id"], off)
            if tag not in self.inputs:
                self.inputs[tag] = self.encode(r, off)
            inputs, positions, desc = self.inputs[tag]
        else:
            inputs, positions, desc = self.encode(r, off, image)
        base = self.rua.net.get_base_model().model
        tokens = self.head.tokens(observed)

        def attach(_, args):
            h = args[0]
            if desc is not None and not semantic_only:
                h = h.index_add(
                    1, positions, self.head.topology(desc).to(h.dtype)[None]
                )
            return (torch.cat([h[:, :-64], tokens[None].to(h.dtype)], dim=1), *args[1:])

        hook = base.language_model.layers[27].register_forward_pre_hook(attach)
        try:
            h = base(**inputs, use_cache=False, return_dict=True).last_hidden_state[
                0, -32:
            ]
        finally:
            hook.remove()
        return self.head.decode(observed, h, None if semantic_only else desc)


def metrics(y, target):
    dist = (y - target).norm(dim=-1)
    return dict(ade=dist.mean().item(), fde=dist[-1].item())


def tensor(row):
    return torch.tensor(row["xy"], device="cuda", dtype=torch.float32)


@torch.no_grad()
def validate(net, val):
    net.rua.eval()
    net.head.eval()
    rows = []
    for r in val:
        xy = tensor(r)
        x, y = xy[:32], xy[32:]
        pred = net(r, x)
        off = net(r, x, True)
        lang = net(r, x, semantic_only=True) if not net.control else pred
        rows.append(
            dict(
                code=r["code"],
                semantic=metrics(lang, y),
                words=lang.tolist(),
                pred=pred.tolist(),
                off=off.tolist(),
                model=metrics(pred, y),
                without=metrics(off, y),
                still=metrics(x[-1], y),
            )
        )
    scores = {
        k: {m: float(np.mean([r[k][m] for r in rows])) for m in ("ade", "fde")}
        for k in ("model", "without", "still", "semantic")
    }
    return rows, scores


def fit(rec, corpus, path, state, notify):
    torch.manual_seed(state["seed"])
    rng = random.Random(state["seed"])
    train, val, prior = prepare(corpus)
    net = JointPolicy(rec, corpus, prior, control=state["control"])
    lora = [p for p in net.rua.net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": net.head.parameters(), "lr": 0.00032, "weight_decay": 1e-2},
            {"params": lora, "lr": 0.00011, "weight_decay": 1e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(len(train) * state["epochs"], 1), eta_min=2e-5
    )
    state.update(
        stage="fit",
        train=len(train),
        validation=len(val),
        steps=len(train) * state["epochs"],
        base=net.rua.sha,
        prior=digest(corpus / "prior.json"),
        schema=prior["schema"],
        lora=sum(p.numel() for p in lora),
    )
    notify()
    for epoch in range(1, state["epochs"] + 1):
        rng.shuffle(train)
        net.head.train()
        net.rua.train()
        losses = []
        for r in train:
            xy = tensor(r)
            opt.zero_grad(set_to_none=True)
            pred = net(r, xy[:32])
            loss = F.mse_loss(pred, xy[32:]) + 0.15 * F.smooth_l1_loss(
                pred.diff(dim=0), xy[32:].diff(dim=0), beta=0.05
            )
            if not torch.isfinite(loss):
                raise ValueError("非有限损失")
            loss.backward()
            if not state["step"]:
                state["gradients"] = {
                    name: float(
                        torch.stack(
                            [
                                p.grad.float().norm()
                                for p in params
                                if p.grad is not None
                            ]
                        ).norm()
                    )
                    for name, params in [
                        ("LoRA", lora),
                        ("history", net.head.history.parameters()),
                        ("time", net.head.time.parameters()),
                        ("readout", net.head.out.parameters()),
                        *(
                            ([("topology", net.head.topology.parameters())])
                            if not net.control
                            else []
                        ),
                    ]
                }
            opt.step()
            sched.step()
            state["step"] += 1
            losses.append(loss.item())
            state["losses"].append(
                dict(epoch=epoch, step=state["step"], code=r["code"], loss=losses[-1])
            )
            notify()
        rows, scores = validate(net, val)
        summary = dict(
            epoch=epoch, step=state["step"], loss=float(np.mean(losses)), **scores
        )
        print(summary, flush=True)
        state["epoch"] = epoch
        state["history"].append(summary)
        save(
            path / f"predictions-{epoch}.json",
            dict(id=state["id"], corpus=corpus.name, epoch=epoch, rows=rows),
        )
        notify()
    net.rua.net.save_pretrained(path / "adapter")
    torch.save(net.head.state_dict(), path / "queries.pt")
    state["weights"] = {
        p.relative_to(path).as_posix(): digest(p)
        for p in [
            path / "queries.pt",
            path / "adapter/adapter_model.safetensors",
            path / "adapter/adapter_config.json",
        ]
    }
    state["stage"] = "reload"
    notify()
    return rows


def run(rec, agent, uid, epochs, control=False):
    root = rec.work / "policy-runs"
    corpus = rec.work / "agent-runs" / key(agent)
    path = root / key(uid)
    if control:
        primary = read(path / "state.json")
        if (
            primary["corpus"] != agent
            or primary["epochs"] != epochs
            or primary["status"] != "complete"
            or primary["graph"] != digest(corpus / "graph.json")
        ):
            raise ValueError("对照实验配置不一致")
        path = path / "control"
    path.mkdir(parents=True)
    state = dict(
        control=control,
        id=uid,
        corpus=agent,
        graph=digest(corpus / "graph.json"),
        status="running",
        pid=os.getpid(),
        stage="load",
        epoch=0,
        epochs=epochs,
        step=0,
        history=[],
        losses=[],
        seed=42,
    )

    def notify():
        state["updated"] = time.time()
        save(path / "state.json", state)

    notify()
    if not control:
        save(root / "latest.json", dict(id=uid))
    try:
        initial = fit(rec, corpus, path, state, notify)
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        train, val, prior = prepare(corpus)
        fresh = JointPolicy(rec, corpus, prior, path / "adapter", control=control)
        fresh.head.load_state_dict(
            torch.load(path / "queries.pt", map_location="cpu", weights_only=True)
        )
        check, metrics_ = validate(fresh, val)
        delta = max(
            float(np.abs(np.array(a[k]) - np.array(b[k])).max())
            for a, b in zip(initial, check, strict=True)
            for k in ("pred", "off")
        )
        if not control:
            # Separate blind replay archive. Online execution never deserializes graph.json.
            save(
                path / "prefix.json",
                {
                    r["code"]: dict(
                        id=r["id"],
                        xy=r["xy"][:32],
                        times=r["times"][:32],
                        frame_sha256=r["frame_sha256"],
                    )
                    for r in val
                },
            )
            state["prefix"] = digest(path / "prefix.json")
        state.update(
            status="complete",
            stage="done",
            reload=dict(count=len(check), distance=delta, **metrics_),
        )
        print(state["reload"], flush=True)
    except Exception as err:
        state.update(status="error", error=f"{type(err).__name__}: {err}"[:320])
        raise
    finally:
        notify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("agent")
    parser.add_argument("uid")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    run(Records(), args.agent, args.uid, args.epochs, args.control)
