"""Time-grounded video understanding. The model receives video tokens, never an archived caption."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from ..files import digest, encode, read, save

PROMPT = """请逐段观察提供的短视频。只回答这一小段内能看见的细节。不要重复通用的作业描述。必须写出画面中的具体位置、颜色或形状，说明从首帧到末帧哪个物体移动、移动方向或变化不明显。观察不到时写“无法辨认”。多画面时指出所描述的子画面。不要猜测目的、设备参数或动作原因。用简体中文输出一个JSON对象，含三个字段。human 取“可见”“不可见”“不确定”之一，能看到手或身体也算可见。activity 取“操作”“准备”“间歇”“无关”“不确定”之一。text 为观察到的具体画面和时间变化，约60个汉字。"""
WINDOW = 4
FPS = 4
SCHEMA = "video-pts-2"


def windows(path):
    """Stream by presentation time. Limit memory to one short window."""
    import av
    import cv2

    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        fps = float(stream.average_rate or 15)
        samples = []
        next_time = 0.0
        start = 0.0
        for i, frame in enumerate(src.decode(stream)):
            pts = frame.time if frame.time is not None else i / fps
            if i == 0:
                origin = pts
            t = max(0.0, pts - origin)
            if samples and t >= start + WINDOW - 1e-6:
                yield start, min(start + WINDOW, t), samples
                samples = []
                start = WINDOW * int((t + 1e-6) / WINDOW)
                next_time = t
            if t < next_time - 1e-6:
                continue
            pixels = frame.to_ndarray(format="rgb24")
            scale = min(1.0, 512 / max(pixels.shape[:2]))
            h, w = (max(64, round(k * scale / 32) * 32) for k in pixels.shape[:2])
            img = cv2.resize(pixels, (w, h), interpolation=cv2.INTER_AREA)
            samples.append((t, i, img))
            next_time = (int(t * FPS + 1e-5) + 1) / FPS
        if samples:
            yield start, t + 1 / fps, samples


def precision():
    import torch

    if not torch.cuda.is_available():
        return "cpu-fp32"
    free, _ = torch.cuda.mem_get_info()
    if free >= 12 * 1024**3:
        return "bf16"
    if free >= 6 * 1024**3 and torch.cuda.is_bf16_supported():
        return "nf4"
    return "cpu-fp32"


class Interpreter:
    def __init__(self, base, mode):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = "cpu" if mode == "cpu-fp32" else "cuda"
        options = {}
        if mode == "nf4":
            from transformers import BitsAndBytesConfig

            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        elif self.device == "cpu":
            torch.set_num_threads(min(8, torch.get_num_threads()))
        self.processor = AutoProcessor.from_pretrained(base, local_files_only=True)
        self.net = AutoModelForImageTextToText.from_pretrained(
            base,
            local_files_only=True,
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map={"": self.device},
            attn_implementation="sdpa",
            **options,
        ).eval()

    def describe(
        self, start, end, samples, *, retry=False, prompt_text=None, parser=None
    ):
        import torch

        instruction = prompt_text or PROMPT
        if retry and prompt_text:
            instruction += "只返回完整 JSON，缩短描述。"
        elif retry:
            instruction += '只写最明显的一项变化，text 限30字。严格按 {"human":"不确定","activity":"不确定","text":"简短描述"} 的格式返回，不加前后缀。'
        msg = [
            {
                "role": "user",
                "content": [{"type": "video"}, {"type": "text", "text": instruction}],
            }
        ]
        prompt = self.processor.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        frames = list(samples)
        if len(frames) % 2:
            frames.append(frames[-1])
        # Provide the real sample times on a millisecond time base.
        ticks = [round((t - start) * 1000) for t, _, _ in frames]
        data = self.processor(
            text=[prompt],
            videos=[np.stack([a[2] for a in frames])],
            video_metadata=[
                {
                    "fps": 1000.0,
                    "frames_indices": ticks,
                    "total_num_frames": max(ticks[-1] + 1, round((end - start) * 1000)),
                }
            ],
            do_sample_frames=False,
            return_tensors="pt",
        ).to(self.device)
        if "video_grid_thw" not in data:
            raise ValueError("模型未读取时序画面")
        with torch.inference_mode():
            out = self.net.generate(
                **data,
                do_sample=False,
                max_new_tokens=300 if retry else 178,
                use_cache=True,
            )
        result = self.processor.decode(
            out[0, data["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        try:
            return (parser or parse)(result)
        except ValueError:
            if retry:
                raise
            return {
                **self.describe(
                    start,
                    end,
                    samples,
                    retry=True,
                    prompt_text=prompt_text,
                    parser=parser,
                ),
                "retry": True,
            }


def parse(result):
    try:
        item = json.loads(result[result.index("{") : result.rindex("}") + 1])
        if (
            item["activity"] in ("操作", "准备", "间歇", "无关", "不确定")
            and item["human"] in ("可见", "不可见", "不确定")
            and isinstance(item["text"], str)
            and item["text"].strip()
        ):
            return {k: item[k] for k in ("human", "activity", "text")}
    except (ValueError, KeyError, TypeError):
        pass
    if (
        result
        and "{" not in result
        and "<tool_call>" not in result
        and re.search("[一-龥]", result)
    ):
        return {"human": "不确定", "activity": "不确定", "text": result[:280]}
    raise ValueError("模型输出无法解析")


def interpret(base, files, cache, progress):
    if not files:
        return {}
    weights = base / "model.safetensors"
    if not weights.exists():
        raise ValueError("未挂载视频模型权重")
    stat = weights.stat()
    stamp = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    fingerprint = cache / "weights.json"
    prev = read(fingerprint) if fingerprint.exists() else {}
    if stamp == prev.get("stamp"):
        model_hash = prev["sha256"]
    else:
        model_hash = digest(weights)
        save(fingerprint, {"stamp": stamp, "sha256": model_hash})
    spec = {
        "version": SCHEMA,
        "model": base.name,
        "weights": model_hash,
        "prompt": PROMPT,
        "window": WINDOW,
        "fps": FPS,
    }
    full_rev = hashlib.sha256(encode(spec).encode()).hexdigest()
    mode = "bf16"
    if any(not (cache / full_rev / (f["sha256"] + ".json")).is_file() for f in files):
        mode = precision()
        if mode != "bf16":
            spec["precision"] = mode
    rev = hashlib.sha256(encode(spec).encode()).hexdigest()
    folder = cache / rev
    save(folder / "model.json", spec)
    engine = None
    output = {}

    def one(entry, n, target):
        nonlocal engine
        rows = []
        for a, b, frames in windows(entry["path"]):
            progress(n, entry["id"], round(a, 2))
            item = {
                "start": round(a, 4),
                "end": round(b, 4),
                "samples": [round(t, 4) for t, _, _ in frames],
            }
            if len(frames) < 2:
                item.update(error="可见帧不足")
            else:
                if not engine:
                    engine = Interpreter(base, mode)
                try:
                    item.update(engine.describe(a, b, frames))
                except ValueError as exc:
                    item.update(error=str(exc)[:90])
            rows.append(item)
            print(
                entry["id"],
                encode({k: v for k, v in item.items() if k != "samples"}),
                flush=True,
            )
        record = {
            "model": base.name,
            "version": rev,
            "precision": mode,
            "windows": rows,
        }
        if rows and all("error" not in v for v in rows):
            save(target, record)
        return record

    for n, entry in enumerate(files):
        target = folder / (entry["sha256"] + ".json")
        full = cache / full_rev / target.name
        if full.is_file():
            output[entry["id"]] = read(full)
            continue
        if target.is_file():
            output[entry["id"]] = read(target)
            continue
        try:
            output[entry["id"]] = one(entry, n, target)
        except Exception as exc:  # noqa: BLE001 - preserve successful items in a batch
            print(entry["id"], type(exc).__name__, str(exc)[:100], flush=True)
            output[entry["id"]] = {
                "model": base.name,
                "version": rev,
                "windows": [],
                "error": "显存不足，未完成解读"
                if "out of memory" in str(exc).lower()
                else "视频解读失败",
            }
    return output


if __name__ == "__main__":
    d = Path(sys.argv[1])
    task = read(d / "inputs.json")

    def update(i, uid, t):
        save(d / "decoding.json", {"step": i, "clip": uid, "second": t})

    save(
        d / "interpretations.json",
        interpret(Path(task["base"]), task["files"], Path(task["cache"]), update),
    )
