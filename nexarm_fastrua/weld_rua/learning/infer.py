"""Single-scene inference without labels. The study may be offline or simulated."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from ..experience.graph import (
    CONDITIONS,
    GEOMETRIES,
    graph,
    measure,
    prior,
    tensors,
    validate_pairs,
)
from ..experience.motion import describe
from ..files import digest, key, load_rows, read, save
from ..transfer.space import retarget, screening
from .train import restore


@torch.no_grad()
def infer(
    folder: Path,
    trained: Path,
    image: Path,
    query: Path,
    output: Path,
    base=None,
    device="cpu",
    fraction=0.29,
):
    """Query fields come from the workpiece, never from the desired action."""
    if output.exists():
        raise FileExistsError(output)
    req = read(query)
    if set(req) != {"id", "geometry", "condition", "region", "instruction", "seam_mm"}:
        raise ValueError("场景只接收标识、几何、条件、区间、指令和实测长度")
    key(req["id"])
    left, right = req["region"]
    if (
        req["geometry"] not in GEOMETRIES
        or req["condition"] not in CONDITIONS
        or not 0.05 < left < right < 0.95
        or not 0 < req["seam_mm"] <= 10000
        or not isinstance(req["instruction"], str)
        or not 0 < len(req["instruction"].strip()) <= 320
    ):
        raise ValueError("场景字段或工件长度无效")
    train = [r for r in load_rows(folder / "demonstrations.jsonl") if r["split"] == "train"]
    bank = measure(validate_pairs(train))
    # Only known workpiece metadata and the train bank are used as inputs.
    row = dict(**req, kind=train[0]["kind"], operator=None)
    info = prior(bank, row)
    if not info["count"]:
        raise ValueError("训练库中没有该条件的示范")
    g = graph(row, info)
    x, adj = tensors(g)
    im = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("工件图像读取失败")
    pixel = torch.tensor(cv2.resize(im, (64, 48)), dtype=torch.float32).permute(2, 0, 1) / 255
    policy, vlm = restore(folder, trained, base, device, fraction)
    policy.eval()
    tokens = policy.encoder(x[None].to(device), adj[None].to(device))
    state = None
    if vlm:
        vlm.eval()
        state = vlm(tokens, row, image, False)[0] * policy.vlm_scale
    q, duration, control = policy(
        tokens,
        pixel[None].to(device),
        torch.tensor([[left, right]], device=device),
        state,
        details=True,
    )
    q = q[0].cpu().numpy()
    # A missing channel remains unobserved. No filling Z from an RGB proxy.
    mask = np.all([r["mask"] for r in train], axis=0).tolist()
    spatial = None
    if all(mask[:3]):
        spatial = retarget(q, req["geometry"], req["seam_mm"], mask)
        spatial["kinematics"] = screening(spatial["xyz_mm"])
    result = {
        "query": req,
        "model": trained.name,
        "source": train[0]["kind"],
        "image_hash": digest(image),
        "observed": mask,
        "prior": info,
        "outside_geometry": req["geometry"] not in {r["geometry"] for r in train},
        "duration": float(duration.exp().item()),
        "features": describe(q, req["region"], mask),
        "graph": g,
        "tokens": tokens[0].cpu().tolist(),
        "controls": control[0].cpu().tolist(),
        "language_state": state[0].cpu().tolist() if state is not None else None,
        "prediction": [[round(float(v), 7) if ok else None for v, ok in zip(p, mask)] for p in q],
        "scene": spatial,
        "scope": "cold_geometric_prediction_only",
    }
    save(output, result)
    return {"samples": len(q), "mask": mask, "duration": result["duration"], "scope": result["scope"]}
