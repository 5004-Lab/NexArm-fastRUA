"""Second pass: semantic veto of geometric candidates with a local image model."""

import argparse
import json
from pathlib import Path

import numpy as np

from .tool_evidence import checked_video, publish

PROMPT = """请判断这张局部照片中心的细长物体。A：清晰可见实体金属焊枪喷嘴，有圆柱形金属管身和端部。B：背景、窗户、墙面、字幕、反光、弧光或看不清实体喷嘴。只能选择 A 或 B，直接输出字母。"""


def crops(row, images):
    valid = [
        i
        for i, d in enumerate(row["frames"])
        if d.get("check") == "anchor" and d.get("tip") is not None
    ]
    if not valid:
        return []
    selections = sorted({valid[round(t * (len(valid) - 1))] for t in (0.1, 0.5, 0.9)})
    pairs = []
    for i in selections:
        pic = images[i]
        d = row["frames"][i]
        tip, shaft = np.array(d["tip"]), np.array(d["shaft"])
        radius = round(np.clip(np.linalg.norm(tip - shaft) * 1.1, 60, 128))
        x, y = np.rint((tip + shaft) / 2).astype(int)
        pairs.append(
            (
                i,
                pic.crop(
                    (
                        max(x - radius, 0),
                        max(y - radius, 0),
                        min(x + radius, pic.width),
                        min(y + radius, pic.height),
                    )
                ),
            )
        )
    return pairs


def classifier(model_dir, device):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(12)
    if device == "cpu" and Path("/proc/meminfo").exists():
        available = int(
            Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
        )
        if available < 30 * 1024**2:
            raise MemoryError(
                "Need 30 GiB free for CPU verification, use a dedicated worker."
            )
    p = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    p.tokenizer.padding_side = "left"
    m = (
        AutoModelForImageTextToText.from_pretrained(
            model_dir,
            dtype=torch.float32 if device == "cpu" else torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .eval()
        .to(device)
    )
    ids = [p.tokenizer.encode(s, add_special_tokens=False) for s in ("A", "B")]
    if not all(len(x) == 1 for x in ids):
        raise ValueError("Expected one token per answer")

    def compare(pics):
        batch = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ]
            for img in pics
        ]
        kw = p.apply_chat_template(
            batch,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        )
        with torch.inference_mode():
            logits = (
                m(**kw.to(device), use_cache=False, logits_to_keep=1)
                .logits[:, -1]
                .float()
            )
        return (logits[:, ids[0][0]] - logits[:, ids[1][0]]).cpu().tolist()

    return compare


def screen(row, scores):
    row["semantic"] = scores
    if len(scores) >= 2 and sum(s["margin"] > 0 for s in scores) > len(scores) // 2:
        return
    row["runs"] = []
    for d in row["frames"]:
        if "tip" in d:
            d["rejected"] = d["tip"]
            d["state"] = "veto"
            for k in (
                "tip",
                "shaft",
                "patch",
                "local",
                "ref",
                "reg",
                "regError",
                "referenceCount",
                "distance",
                "newErr",
                "prevErr",
                "probe",
                "feed",
                "lateral",
                "speed",
                "turn",
                "still",
            ):
                d.pop(k, None)


def main(graph, ledger, out, model, device):
    from ..studio.records import Records
    from .observation_audit import frames

    rec = Records()
    hashes = {}
    rows = json.loads((ledger / "evidence.json").read_text(encoding="utf8"))
    refs = {r["code"]: r for r in json.loads(graph.read_text(encoding="utf8"))["rows"]}
    query = []
    for row in rows:
        if not any(d.get("tip") is not None for d in row["frames"]):
            continue
        ref = refs[row["code"]]
        if row["sha256"] != ref["sha256"] or [d["time"] for d in row["frames"]] != [
            round(t, 7) for t in ref["times"]
        ]:
            raise ValueError(row["code"])
        pairs = crops(row, frames(checked_video(rec, row, hashes), ref))
        query.append((row, pairs))
    if query:
        compare = classifier(model, device)
        for row, pairs in query:
            values = compare([p for _, p in pairs]) if pairs else []
            print(row["code"], values, flush=True)
            screen(
                row,
                [
                    {"i": i, "margin": s}
                    for (i, _), s in zip(pairs, values, strict=True)
                ],
            )
    publish(rows, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("graph", "ledger", "out", "model"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    main(a.graph, a.ledger, a.out, a.model, a.device)
