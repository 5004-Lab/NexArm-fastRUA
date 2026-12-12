"""Pair-preserving minibatches, train-only graphs, held-out prediction and reproducible weights."""

from __future__ import annotations

import random
import time

import cv2
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from ..experience.graph import graph, measure, prior, tensors, validate_pairs
from ..experience.motion import SCALE, describe, feature_mask, features
from ..files import digest, encode, inside, key, load_rows, read, save
from .policy import SplinePolicy, losses


class Samples:
    def __init__(self, folder):
        self.folder = folder
        rows = load_rows(folder / "demonstrations.jsonl")
        pairs = validate_pairs(rows)
        # Never trust a user-supplied graph to be leakage free.
        bank = measure(pairs)
        self.records = [row for pair in pairs for row in pair]
        self.data = {}
        for row in self.records:
            image = inside(folder, row["image"])
            if digest(image) != row["image_hash"]:
                raise ValueError("图片摘要不一致 " + row["id"])
            im = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            pixel = torch.tensor(cv2.resize(im, (64, 48)), dtype=torch.float32).permute(2, 0, 1) / 255
            x, adj = tensors(graph(row, prior(bank, row)))
            self.data[row["id"]] = {
                "x": x,
                "adj": adj,
                "pixels": pixel,
                "q": torch.tensor(row["q"], dtype=torch.float32),
                "duration": torch.tensor(row["duration"], dtype=torch.float32),
                "mask": torch.tensor(row["mask"], dtype=torch.float32),
                "region": torch.tensor(row["region"], dtype=torch.float32),
            }

    def split(self, name):
        return [r for r in self.records if r["split"] == name]

    def batch(self, rows, device):
        return {
            k: torch.stack([self.data[r["id"]][k] for r in rows]).to(device)
            for k in self.data[rows[0]["id"]]
        }


def forward(policy, vlm, ds, rows, batch, supervise=False, details=False):
    tokens = policy.encoder(batch["x"], batch["adj"])
    lm_loss, state = tokens.new_zeros(()), None
    if vlm is not None:
        states, scores = zip(
            *(
                vlm(tok[None], row, ds.folder / row["image"], supervise)
                for tok, row in zip(tokens, rows)
            )
        )
        state = torch.cat(states) * getattr(policy, "vlm_scale", 1.0)
        lm_loss = torch.stack(scores).mean()
    if details:
        pred, log_time, controls = policy(tokens, batch["pixels"], batch["region"], state, details=True)
        return pred, log_time, {"tokens": tokens, "controls": controls, "language_state": state}
    pred, log_time = policy(tokens, batch["pixels"], batch["region"], state)
    return pred, log_time, lm_loss


def record(out, data):
    with (out / "epochs.jsonl").open("a", encoding="utf-8") as f:
        f.write(encode(data) + "\n")
    print(encode(data), flush=True)


@torch.no_grad()
def assess(ds, rows, policy, vlm, device, export=False, details=False):
    policy.eval()
    if vlm is not None:
        vlm.eval()
    predictions, scores = [], []
    for i in range(0, len(rows), 2 if vlm else 32):
        group = rows[i : i + (2 if vlm else 32)]
        batch = ds.batch(group, device)
        q, log_time, out = forward(policy, vlm, ds, group, batch, details=details)
        target = batch["q"]
        f = (features(q, batch["region"]) - features(target, batch["region"])).abs() / q.new_tensor(
            SCALE
        )
        observed = feature_mask(batch["mask"])
        per_item = (f.mean(1) * observed).sum(-1) / observed.sum(-1).clamp_min(1)
        ade = (q[:, :, :2] - target[:, :, :2]).norm(dim=-1).mean(-1)
        for j, r in enumerate(group):
            scores.append(
                [float(ade[j]), float(per_item[j]), abs(float(log_time[j].exp()) - r["duration"])]
            )
            if export:
                pred = q[j].cpu().numpy().round(7)
                predictions.append(
                    {
                        "id": r["id"],
                        "pair": r["pair"],
                        "split": r["split"],
                        "kind": r["kind"],
                        "geometry": r["geometry"],
                        "side": r["side"],
                        "region": r["region"],
                        "mask": r["mask"],
                        "duration": float(log_time[j].exp()),
                        "reference": pred.tolist(),
                        "ade": float(ade[j]),
                        "features": describe(pred, r["region"], r["mask"]),
                    }
                )
                if details:
                    predictions[-1].update(
                        {k: v[j].cpu().tolist() for k, v in out.items() if v is not None}
                    )
    if not scores or not np.isfinite(scores).all():
        raise ValueError("缺少独立留出记录或输出非有限")
    return dict(zip(("ade", "feature_mae", "time_mae"), np.mean(scores, axis=0).tolist())), predictions


def setup(seed, device, fraction):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(min(3, torch.get_num_threads()))
    if device == "cuda":
        if not 0 < fraction <= 1:
            raise ValueError("显存比例无效")
        free, total = torch.cuda.mem_get_info()
        if free < fraction * total + (900 << 20):
            raise RuntimeError("可用显存不足，未停止其他进程")
        torch.cuda.set_per_process_memory_fraction(fraction)


def text_records(captions):
    rows = load_rows(captions / "text.jsonl")
    groups, ids = {}, set()
    for r in rows:
        if (
            r["kind"] != "archive_rgb"
            or digest(inside(captions, r["image"])) != r["image_hash"]
            or r["id"] in ids
            or r["split"] not in ("train", "val")
            or not r["caption"].strip()
            or r["scope"] != "weak-caption-only"
        ):
            raise ValueError("图文记录无效")
        ids.add(key(r["id"]))
        for col in ("group", "sha256", "image_hash"):
            if groups.setdefault((col, r[col]), r["split"]) != r["split"]:
                raise ValueError("视频、画面或同源分组跨集合")
    return rows


@torch.no_grad()
def caption_score(vlm, captions, rows, device):
    if not rows:
        return None
    values = []
    vlm.eval()
    for row in rows:
        _, loss = vlm(
            torch.zeros(1, 4, 48, device=device), row, captions / row["image"], True, caption=True
        )
        values.append(float(loss))
    return float(np.mean(values))


def train(
    folder,
    out,
    epochs=60,
    seed=42,
    device="cpu",
    base=None,
    nf4=False,
    init=None,
    fraction=0.29,
    captions=None,
    exp_weight=0.15,
    action_lr=None,
    vlm_scale=1.0,
):
    setup(seed, device, fraction)
    if (
        epochs < 1
        or (nf4 and not base)
        or (captions and not base)
        or not 0 < vlm_scale <= 1
        or not 0 <= exp_weight < float("inf")
    ):
        raise ValueError("训练配置无效")
    ds = Samples(folder)
    train_rows = ds.split("train")
    if not train_rows or not ds.split("val") or not ds.split("test"):
        raise ValueError("需要互斥的 train / val / test 示范")
    if len({r["operator"] for r in train_rows}) < 2:
        raise ValueError("至少两名训练操作者才能排除当前操作者并构建先验")
    policy = SplinePolicy().to(device)
    policy.vlm_scale = vlm_scale
    if init:
        init_config = read(init / "config.json")
        if init_config["data_sha256"] != digest(folder / "demonstrations.jsonl"):
            raise ValueError("预训练权重与示范分组不符")
        policy.load_state_dict(torch.load(init / "policy.pt", map_location=device, weights_only=True))
    vlm = None
    if action_lr is None:
        action_lr = 3e-4 if base else 0.002
    if not 0 < action_lr < float("inf"):
        raise ValueError("无效学习率")
    params = [{"params": list(policy.parameters()), "lr": action_lr}]
    media, held_text = [], []
    if base:
        from .fast_rua import FastRUA

        vlm = FastRUA(base, device, nf4)
        params += [
            {"params": list(vlm.bridge.parameters()), "lr": 1.0e-4},
            {"params": [p for p in vlm.net.parameters() if p.requires_grad], "lr": 4e-5},
        ]
        if captions:
            text = text_records(captions)
            media = [r for r in text if r["split"] == "train"]
            held_text = [r for r in text if r["split"] == "val"]
    trained = [p for group in params for p in group["params"] if p.requires_grad]
    opt = torch.optim.AdamW(params, weight_decay=0.003)
    size = 1 if base else 6
    pair_indices = list(range(len(train_rows) // 2))
    rng = random.Random(seed)
    meta = {
        "backend": "Fast-RUA-4B-SFT" if vlm else "standalone-cnn",
        "kind": train_rows[0]["kind"],
        "seed": seed,
        "epochs": epochs,
        "nf4": nf4,
        "trainable": sum(p.numel() for p in trained),
        "exp_weight": exp_weight,
        "pair_counts": {k: len(ds.split(k)) // 2 for k in ("train", "val", "test")},
        "data_sha256": digest(folder / "demonstrations.jsonl"),
        "init_sha256": digest(init / "policy.pt") if init else None,
        "base_sha256": vlm.sha if vlm else None,
        "archive_caption_count": len(media),
        "caption_sha256": digest(captions / "text.jsonl") if captions else None,
        "archive_validation_count": len(held_text),
        "action_lr": action_lr,
        "vlm_scale": vlm_scale,
        "initial_caption_nll": caption_score(vlm, captions, held_text, device),
        "lora_rank": 8 if vlm else None,
        "device": device,
        "torch": str(torch.__version__),
    }
    save(out / "config.json", meta)
    start = time.monotonic()
    step = 0
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        policy.train()
        if vlm:
            vlm.train()
        rng.shuffle(pair_indices)
        rng.shuffle(media)
        metrics = []
        for i in range(0, len(pair_indices), size):
            ids = pair_indices[i : i + size]
            group = [train_rows[2 * j + k] for j in ids for k in (0, 1)]
            batch = ds.batch(group, device)
            opt.zero_grad(set_to_none=True)
            pred, duration, lang = forward(policy, vlm, ds, group, batch, True)
            traj, exp = losses(pred, duration, batch)
            loss = traj + exp_weight * exp + 0.1 * lang
            loss.backward()
            vqa = 0.0
            if media and vlm:
                # Archive text is auxiliary supervision only. No arc point is used
                # as the target of an action or as a condition-specific pair.
                for row in media[i :: len(pair_indices)]:
                    _, value = vlm(
                        torch.zeros(1, 4, 48, device=device),
                        row,
                        captions / row["image"],
                        True,
                        caption=True,
                    )
                    (0.025 * value).backward()
                    vqa += float(value.detach())
            norm = clip_grad_norm_(trained, 1.0, error_if_nonfinite=True)
            opt.step()
            step += 1
            metrics.append([float(x.detach()) for x in (traj, exp, lang, norm)] + [vqa])
            if vlm:
                batch_media = media[i :: len(pair_indices)]
                progress = {
                    "epoch": epoch,
                    "epochs": epochs,
                    "step": step,
                    "total": epochs * len(pair_indices),
                    "last_pair": group[-1]["pair"],
                    "videos": [r["id"] for r in batch_media],
                    "trajectory": metrics[-1][0],
                    "experience": metrics[-1][1],
                    "language": metrics[-1][2],
                    "grad_norm": metrics[-1][3],
                    "caption": vqa / len(batch_media) if batch_media else None,
                    "seconds": round(time.monotonic() - start, 3),
                }
                with (out / "steps.jsonl").open("a", encoding="utf-8") as fp:
                    fp.write(encode(progress) + "\n")
                save(out / "progress.json", progress)
        val, _ = assess(ds, ds.split("val"), policy, vlm, device)
        avg = np.mean(metrics, 0).tolist()
        item = {
            "epoch": epoch,
            "steps": step,
            "trajectory": avg[0],
            "experience": avg[1],
            "language": avg[2],
            "grad_norm": avg[3],
            "caption": sum(m[4] for m in metrics) / max(1, len(media)),
            "validation": val,
            "caption_val": caption_score(vlm, captions, held_text, device),
            "seconds": round(time.monotonic() - start, 2),
        }
        history.append(item)
        record(out, item)
        score = val["ade"] + 0.01 * val["feature_mae"]
        if score < best:
            best = score
            torch.save(policy.state_dict(), out / "policy.pt")
            if vlm:
                torch.save(vlm.bridge.state_dict(), out / "bridge.pt")
                vlm.net.save_pretrained(out / "lora")
            save(out / "selected.json", item)
    policy.load_state_dict(torch.load(out / "policy.pt", map_location=device, weights_only=True))
    if vlm:
        vlm.bridge.load_state_dict(
            torch.load(out / "bridge.pt", map_location=device, weights_only=True)
        )
        vlm.net.load_adapter(str(out / "lora"), adapter_name="selected")
        vlm.net.set_adapter("selected")
    scores, predictions = assess(ds, ds.split("test"), policy, vlm, device, True)
    results = dict(
        **meta,
        selected=read(out / "selected.json"),
        test=scores,
        peak_mib=round(torch.cuda.max_memory_reserved() / 2**20) if device == "cuda" else None,
        seconds=round(time.monotonic() - start, 2),
    )
    save(out / "predictions.jsonl", predictions, lines=True)
    save(out / "result.json", results)
    return results


def restore(folder, trained, base=None, device="cpu", fraction=0.29):
    config = read(trained / "config.json")
    if digest(folder / "demonstrations.jsonl") != config["data_sha256"]:
        raise ValueError("示范版本与模型记录不一致")
    setup(config["seed"], device, fraction)
    policy = SplinePolicy().to(device)
    policy.vlm_scale = config.get("vlm_scale", 1.0)
    policy.load_state_dict(torch.load(trained / "policy.pt", map_location=device, weights_only=True))
    vlm = None
    if config["base_sha256"]:
        from .fast_rua import FastRUA

        if not base:
            raise ValueError("请提供训练使用的基座目录")
        vlm = FastRUA(base, device, config["nf4"], trained / "lora")
        if vlm.sha != config["base_sha256"]:
            raise ValueError("推理与训练基座不一致")
        vlm.bridge.load_state_dict(
            torch.load(trained / "bridge.pt", map_location=device, weights_only=True)
        )
    return policy, vlm


def predict(folder, trained, output, base=None, device="cpu", fraction=0.29):
    if output.exists():
        raise FileExistsError(output)
    ds = Samples(folder)
    policy, vlm = restore(folder, trained, base, device, fraction)
    _, records = assess(ds, ds.records, policy, vlm, device, True, details=True)
    known = {p["id"]: p["reference"] for p in load_rows(trained / "predictions.jsonl")}
    held = {p["id"]: p["reference"] for p in records if p["split"] == "test"}
    if held.keys() != known.keys():
        raise ValueError("留出集发生变化")
    drift = max(float(np.abs(np.subtract(held[k], known[k])).max()) for k in held)
    save(output, records, lines=True)
    return {"predictions": len(records), "max_reload_difference": drift, "sha256": digest(output)}
