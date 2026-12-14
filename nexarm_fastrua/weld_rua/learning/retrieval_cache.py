"""Cache the frozen prefix immediately before the final attention block."""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps

from ..files import digest, key, read
from ..studio.records import Records
from .fast_rua import check_base

PROMPT = "根据观察图像和当前运动状态，检索相关示范，预测交互点随后连续运动的位置。"


@torch.no_grad()
def encode_images(base, frames, *, compact=False):
    from accelerate import cpu_offload
    from transformers import AutoModelForImageTextToText, AutoProcessor

    sha = check_base(base)
    model = AutoModelForImageTextToText.from_pretrained(
        base,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cpu",
        attn_implementation="sdpa",
    ).model.eval()
    proc = AutoProcessor.from_pretrained(base, local_files_only=True)
    if compact:
        # Fetch only the word embeddings in this batch, before CUDA dispatch.
        # A full vocabulary lookup table would consume 1.2 GB of device RAM.
        class WordLookup(torch.nn.Module):
            def __init__(self, table):
                super().__init__()
                self.weight = table.detach().cpu()

            def forward(self, ids):
                return torch.nn.functional.embedding(ids.cpu(), self.weight).to(
                    ids.device
                )

        model.language_model.embed_tokens = WordLookup(
            model.language_model.embed_tokens.weight
        )
    # Offload frozen layers between forwards on a shared GPU.
    cpu_offload(model, execution_device=torch.device("cuda:0"), offload_buffers=True)
    cached = []

    def capture(_, args, kwargs):
        cached.append(args[0].detach().cpu())

    layer = model.language_model.layers[31]
    if layer.block_type != "full_attention" or len(model.language_model.layers) != 32:
        raise RuntimeError("Unexpected language encoder")
    handle = layer.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        batch_size = 8 if compact else 5
        for start in range(0, len(frames), batch_size):
            conversations = []
            for frame in frames[start : start + batch_size]:
                with Image.open(frame) as img:
                    image = ImageOps.pad(
                        img.convert("RGB"), (192, 192), color="#808080"
                    )
                conversations.append(
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": image},
                                {"type": "text", "text": PROMPT},
                            ],
                        }
                    ]
                )
            batch = proc.apply_chat_template(
                conversations,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            )
            inputs = {
                k: v.to(
                    "cuda", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype
                )
                for k, v in batch.items()
                if torch.is_tensor(v)
            }
            if not inputs["attention_mask"].all():
                raise ValueError("Variable image-token count")
            model(**inputs, use_cache=False, return_dict=True)
            print(
                start, cached[-1].shape, torch.cuda.max_memory_allocated(), flush=True
            )
    finally:
        handle.remove()
    hidden = torch.cat(cached)
    if not torch.isfinite(hidden).all() or hidden.shape[0] != len(frames):
        raise ValueError("Invalid cached states")
    return hidden, sha


def extract(base, corpus, output, *, teaching=False):
    data = read(corpus / "graph.json")
    splits = {"train", "validation", "test"} if teaching else {"train", "validation"}
    rows = [r for r in data["rows"] if r["split"] in splits]
    frames = []
    for row in rows:
        frame = corpus / "frames" / (key(row["id"]) + ".jpg")
        if digest(frame) != row["frame_sha256"]:
            raise ValueError("Frame version changed")
        frames.append(frame)
    hidden, sha = encode_images(base, frames, compact=teaching)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "hidden": hidden,
            "codes": [r["code"] for r in rows],
            "base": sha,
            "graph": digest(corpus / "graph.json"),
            "prompt": PROMPT,
        },
        output,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("agent")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rec = Records()
    extract(rec.base, rec.work / "agent-runs" / key(args.agent), args.output)
