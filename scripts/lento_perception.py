"""Local-only CPU perception for a single shared GPU. Uses the pinned RUAInfer front end."""
from __future__ import annotations

import asyncio
import base64
import functools
import hashlib
from io import BytesIO
import json
import logging
import os
from pathlib import Path

from aiohttp import web
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("LENTO_MODELS", "/mnt/disk_2T/wangji/models"))
LOCK = json.loads((ROOT / "deploy/perception-lock.json").read_text())
MOLMO = MODELS / "Molmo2-8B"
QUANT = MODELS / "Molmo2-8B-INT8"
MATCHER = MODELS / "siglip2-base-patch16-224"
DETECTOR = MODELS / "FastSAM/FastSAM-x.pt"


def check(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"Invalid checksum for {path.name}")


def available():
    return {"point": (QUANT / "verified.json").is_file(),
            "regions": (MATCHER / "verified.json").is_file()}


@functools.lru_cache(maxsize=1)
def segmenter():
    from ruainfer.core.config import ModelConfig
    from ruainfer.core.roles import ModelRole
    from ruainfer.models.fast_perception import _PyTorchRegionFrontend

    for name, (_, sha) in LOCK["google/siglip2-base-patch16-224"].items():
        check(MATCHER / name, sha)
    check(DETECTOR, LOCK["FastSAM-x.pt"])
    config = ModelConfig(role=ModelRole.SEGMENTER, model_id="FastSAM-x+SigLIP2", engine_args={
        "detector_checkpoint": str(DETECTOR), "matcher_checkpoint": str(MATCHER),
        "local_files_only": True, "device": "cpu", "image_size": 512, "max_proposals": 16,
        "allowed_categories": ["table", "drawer", "handle", "cup", "bowl", "plate", "bottle", "box",
                               "block", "screwdriver", "basket", "robot gripper", "robot arm", "stove",
                               "burner", "mug", "pot", "can", "book", "tray", "spoon", "unknown"]})
    return _PyTorchRegionFrontend(config)


def distinct_regions(proposals):
    # FastSAM can return overlapping parts of one object, or the entire
    # tabletop with a foreground label. Keep one high-ranked box per object.
    kept = []
    for region in proposals:
        x, y, right, bottom = region["box"]
        area = (right-x)*(bottom-y)
        if area <= 0 or (region["label"] != "table" and area > 520000):
            continue
        for previous in kept:
            if previous["label"] != region["label"]:
                continue
            a, b, c, d = previous["box"]
            overlap = max(0, min(c,right)-max(x,a))*max(0, min(d,bottom)-max(y,b))
            if overlap > .55*(area + (c-a)*(d-b) - overlap):
                break
        else:
            kept.append(region)
    return kept[:10]


def regions(img, body):
    w, h = img.size
    valid = np.ones((h, w), dtype=bool)
    if body.get("valid"):
        mask = np.frombuffer(base64.b64decode(body["valid"], validate=True), dtype=np.uint8)
        valid = np.unpackbits(mask, count=h*w).reshape(h, w).astype(bool)
    frames, _ = segmenter().perceive_raw("observation", [(np.asarray(img), valid)])
    out = []
    for region in frames[0]:
        label = region["label"]["category"]
        if label == "unknown":
            continue
        box = np.asarray(region["box_xyxy"], float) / [w, h, w, h]
        out.append({"label": label, "box": np.rint(box*1000).astype(int).tolist()})
    return {"regions": distinct_regions(out)}


@functools.lru_cache(maxsize=1)
def pointer():
    from accelerate import init_empty_weights
    from safetensors import safe_open
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    # The Molmo2 repository includes custom Python. Check it before enabling local auto_map.
    for name, (_, sha) in LOCK["allenai/Molmo2-8B"].items():
        if not name.endswith(".safetensors"):
            check(MOLMO / name, sha)
    options = dict(trust_remote_code=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(MOLMO, **options)
    cfg = AutoConfig.from_pretrained(MOLMO, **options)
    with init_empty_weights():
        model = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True)
    manifest = json.loads((QUANT / "verified.json").read_text())
    expected = {name for name in LOCK["allenai/Molmo2-8B"] if name.endswith(".safetensors")}
    if set(manifest) != expected:
        raise ValueError("Incomplete Molmo2 checkpoint")
    pending = set(dict(model.named_parameters()))
    for filename, sha in manifest.items():
        path = QUANT / filename
        check(path, sha)
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.endswith(".scale"):
                    continue
                pending.remove(key)
                layer, param = key.rsplit(".", 1)
                module = model.get_submodule(layer)
                value = f.get_tensor(key)
                if value.shape != getattr(module, param).shape:
                    raise ValueError(f"Bad tensor dimensions for {key}")
                if value.dtype == torch.int8:
                    if not isinstance(module, torch.nn.Linear) or module.bias is not None:
                        raise ValueError(f"Unexpected INT8 layer {key}")
                    scale = f.get_tensor(key+".scale")
                    qt = torch._make_per_channel_quantized_tensor(value, scale, torch.zeros_like(scale, dtype=torch.long), 0)
                    linear = torch.ao.nn.quantized.dynamic.Linear(module.in_features, module.out_features, bias_=False)
                    linear.set_weight_bias(qt, None)
                    model.set_submodule(layer, linear)
                    del qt
                else:
                    setattr(module, param, torch.nn.Parameter(value.float(), requires_grad=False))
    if pending:
        raise ValueError(f"Missing {len(pending)} Molmo2 tensors")
    # The model normally concatenates both embedding matrices on each generated token.
    embedding = model.get_input_embeddings()
    model.set_input_embeddings(torch.nn.Embedding.from_pretrained(
        torch.cat([embedding.embedding, embedding.new_embedding], dim=0), freeze=True))
    return processor, model.eval()


def point(img, body):
    import torch
    from ruainfer.models.molmo.parsing import parse_surface_point
    from ruainfer.models.molmo.prompts import surface_point_prompt

    processor, model = pointer()
    prompt = surface_point_prompt(body["query"])
    messages = [{"role": "user", "content": [{"type":"image", "image":img},
                                             {"type":"text", "text":prompt}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True, max_crops=2)
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=64)
    tokens = output[0, inputs["input_ids"].shape[-1]:]
    raw = processor.tokenizer.decode(tokens, skip_special_tokens=True)
    xy = parse_surface_point(raw)
    return {"xy": [round(x) for x in xy] if xy else None, "tokens": len(tokens)}


def process(op, body):
    data = base64.b64decode(body["image"], validate=True)
    with Image.open(BytesIO(data)) as src:
        if src.format != "JPEG" or src.width*src.height > 4096*2160:
            raise ValueError("Expected a camera JPEG")
        img = src.convert("RGB")
    return (point if op == "point" else regions)(img, body)


async def handle(request):
    op = request.match_info["op"]
    if not available().get(op):
        return web.json_response({"error":"model not ready"}, status=503)
    body = await request.json()
    if not isinstance(body, dict) or not isinstance(body.get("image"), str) or (
            op == "point" and (not isinstance(body.get("query"), str) or not 0 < len(body["query"]) <= 200)):
        raise web.HTTPBadRequest()
    async with request.app["lock"]:
        try:
            return web.json_response(await asyncio.to_thread(process, op, body))
        except Exception:
            logging.exception("Lento perception failed")
            return web.json_response({"error":"perception failed"}, status=500)


async def health(request):
    return web.json_response(available())


if __name__ == "__main__":
    import torch
    torch.set_num_threads(16)
    torch.set_num_interop_threads(1)
    app = web.Application(client_max_size=4 << 20)
    app["lock"] = asyncio.Lock()
    app.router.add_post("/{op:point|regions}", handle)
    app.router.add_get("/health", health)
    web.run_app(app, host="127.0.0.1", port=18886, access_log=None)
