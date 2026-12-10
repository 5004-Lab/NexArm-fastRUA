"""Single-GPU Transformers baseline and SAM3 text / point / box APIs.

This is a deployment baseline, not a claim of DFlash2 or sub-second inference.
The CUDA lock serializes VLM and SAM3 workloads on the shared 24 GB device.
"""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
import copy
from io import BytesIO
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid

import numpy as np
from PIL import Image


def parse_reply(text):
    calls = []
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    if text.count("<tool_call>") != len(blocks):
        raise ValueError("Incomplete generated tool call; no code was executed")
    for raw in blocks:
        if raw.lstrip().startswith("{"):
            item = json.loads(raw)
        else:
            # Released Qwen3.5 Fast-RUA templates use function/parameter XML, not JSON.
            match = re.fullmatch(r"<function=([A-Za-z_][A-Za-z_0-9]*)>\s*(.*?)\s*</function>", raw, re.S)
            if match is None:
                raise ValueError("Malformed generated function call")
            arguments = {}
            pattern = r"<parameter=([A-Za-z_][A-Za-z_0-9]*)>\n?(.*?)\n?</parameter>"
            rest = re.sub(pattern, "", match[2], flags=re.S).strip()
            if rest:
                raise ValueError("Malformed generated function parameters")
            for key, value in re.findall(pattern, match[2], re.S):
                if key in arguments:
                    raise ValueError("Duplicate generated function parameter")
                arguments[key] = value
            item = {"name": match[1], "arguments": arguments}
        if item.get("name") not in ("python", "finish") or not isinstance(item.get("arguments"), dict):
            raise ValueError("Unsupported generated tool call")
        required = {"code"} if item["name"] == "python" else {"status", "summary"}
        if set(item["arguments"]) != required or not all(isinstance(v, str) for v in item["arguments"].values()):
            raise ValueError("Generated tool parameters do not match the schema")
        calls.append({"id": "call_"+uuid.uuid4().hex[:16], "type": "function", "function": {
            "name": item["name"], "arguments": json.dumps(item["arguments"], ensure_ascii=False)}})
    prose = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
    prose = re.sub(r"<think>.*?</think>", "", prose, flags=re.S).strip()
    return {"role": "assistant", "content": prose, **({"tool_calls": calls} if calls else {})}


def hf_messages(messages):
    messages = copy.deepcopy(messages)
    for message in messages:
        if isinstance(message.get("content"), list):
            for part in message["content"]:
                if part.get("type") == "image_url":
                    url = part.pop("image_url")["url"]
                    # Only inline images are accepted; model requests cannot fetch arbitrary URLs.
                    if not url.startswith(("data:image/jpeg;base64,", "data:image/png;base64,")):
                        raise ValueError("Only inline JPEG/PNG images are accepted")
                    part.update(type="image", image=url)
        for call in message.get("tool_calls", []):
            fn = call["function"]
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"])
    return messages


class Engine:
    def __init__(self, model_path, sam3_path):
        import torch
        from transformers import (AutoModelForImageTextToText, AutoProcessor, Sam3Model, Sam3Processor,
                                  Sam3TrackerModel, Sam3TrackerProcessor)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for GPU serving")
        self.torch = torch
        self.lock = threading.Lock()
        self.images = OrderedDict()
        self.images_lock = threading.Lock()
        self.vision_cache=OrderedDict()
        from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available
        self.fast_kernels=bool(is_fast_path_available)
        self.max_context_tokens=int(os.environ.get('MAX_CONTEXT_TOKENS','24576'))
        self.model_name = Path(model_path).name
        print("Loading Fast-RUA", model_path, flush=True)
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa",
            local_files_only=True).eval()
        print("Loading SAM3", sam3_path, flush=True)
        self.sam_processor = Sam3Processor.from_pretrained(sam3_path, local_files_only=True)
        self.sam = Sam3Model.from_pretrained(sam3_path, dtype=torch.bfloat16,
                                           local_files_only=True).to("cuda").eval()
        self.tracker_processor = Sam3TrackerProcessor.from_pretrained(sam3_path, local_files_only=True)
        self.tracker = Sam3TrackerModel.from_pretrained(sam3_path, dtype=torch.bfloat16,
                                                       local_files_only=True).to("cuda").eval()
        print("GPU models ready", flush=True)

    def chat(self, body):
        if body.get("stream"):
            raise ValueError("This baseline serves non-streaming requests")
        if body.get("model", self.model_name) != self.model_name:
            raise ValueError("Requested model does not match the loaded checkpoint")
        max_tokens = int(body.get("max_tokens", 384))
        if not 1 <= max_tokens <= 1024:
            raise ValueError("max_tokens must be 1..1024")
        started = time.perf_counter()
        with self.lock, self.torch.inference_mode():
            messages=hf_messages(body['messages'])
            omitted=0
            while True:
                inputs = self.processor.apply_chat_template(
                    messages, tools=body.get("tools"), tokenize=True,
                    add_generation_prompt=True, return_dict=True, return_tensors="pt", enable_thinking=False)
                if inputs['input_ids'].shape[1]+max_tokens<=self.max_context_tokens:break
                turns=[i for i,m in enumerate(messages) if m.get('role')=='assistant']
                if len(turns)<=2:
                    raise ValueError(f"Initial task and recent turns require {inputs['input_ids'].shape[1]} tokens; configured context limit is {self.max_context_tokens}")
                # Keep the original task and complete recent tool-call/response groups.
                # Python state and the full UI/disk records are unaffected by this input window.
                del messages[turns[0]:turns[1]]
                omitted+=1
            if omitted:print(f'Context window: omitted {omitted} old turns; input {inputs["input_ids"].shape[1]} tokens',flush=True)
            inputs = inputs.to("cuda")
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(self.torch.bfloat16)
            count = inputs["input_ids"].shape[1]
            prepared=time.perf_counter()
            generated = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
            new = generated[:, count:]
            raw = self.processor.batch_decode(new, skip_special_tokens=False)[0]
            for token in ("<|im_end|>", "<|endoftext|>"):
                raw = raw.replace(token, "")
            response = {"id": "chatcmpl-"+uuid.uuid4().hex, "object": "chat.completion",
                        "model": self.model_name, "choices": [{"index": 0, "message": parse_reply(raw),
                        "finish_reason": "length" if new.shape[1] == max_tokens else "stop"}],
                        "usage": {"prompt_tokens": count, "completion_tokens": new.shape[1],
                                  "total_tokens": generated.shape[1]},
                        "timing": {"total_seconds": time.perf_counter()-started,
                                   "prepare_seconds":prepared-started,
                                   "generate_seconds":time.perf_counter()-prepared}, "raw_text": raw}
            response['context']={'limit_tokens':self.max_context_tokens,'omitted_old_turns':omitted}
            return response

    def upload(self, body):
        h, w = body["shape"]
        if type(h) is not int or type(w) is not int or not 1 <= h <= 2048 or not 1 <= w <= 2048:
            raise ValueError("Invalid image dimensions")
        raw = base64.b64decode(body["rgb_b64"], validate=True)
        if len(raw) != h*w*3:
            raise ValueError("RGB payload size mismatch")
        rgb = np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()
        from . import enable_upstream
        enable_upstream()
        from rua_harness.vision.sam3_client import image_id
        key = image_id(rgb)
        with self.images_lock:
            self.images[key] = rgb
            self.images.move_to_end(key)
            while len(self.images) > 12:
                self.images.popitem(last=False)
        return {"image_id": key, "h": h, "w": w}

    def segment(self, body):
        text = body.get('text')
        geometric = 'points' in body or 'box' in body
        if geometric and text is not None or not geometric and (not isinstance(text,str) or not text.strip()):
            raise ValueError('Give either text, or points and/or a box')
        with self.images_lock:
            rgb = self.images.get(body["image_id"])
        if rgb is None:
            raise KeyError("unknown image")
        limit = int(body.get("max_masks", 8))
        threshold = float(body.get("min_score", .25))
        if not 1 <= limit <= 64 or not 0 <= threshold <= 1:
            raise ValueError("Invalid mask limit or score threshold")
        t0 = time.perf_counter()
        with self.lock, self.torch.inference_mode(), self.torch.autocast('cuda',dtype=self.torch.bfloat16):
            feature_key=('tracker' if geometric else 'detector',body['image_id'])
            reused=feature_key in self.vision_cache
            if geometric:
                prompts = {}
                if 'points' in body:
                    points=np.asarray(body['points'],float)
                    labels=np.asarray(body.get('labels',[1]*len(points)),int)
                    if points.ndim!=2 or points.shape[1]!=2 or not len(points) or not np.isfinite(points).all() or labels.shape!=(len(points),) or not np.isin(labels,[0,1]).all():
                        raise ValueError('Point prompts require finite xy pairs and matching 0/1 labels')
                    prompts.update(input_points=[[points.tolist()]],input_labels=[[labels.tolist()]])
                if 'box' in body:
                    box=np.asarray(body['box'],float)
                    if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[2:]<=box[:2]):
                        raise ValueError('Box prompts require x0,y0,x1,y1 bounds')
                    prompts['input_boxes']=[[box.tolist()]]
                inputs=self.tracker_processor(images=Image.fromarray(rgb),return_tensors='pt',**prompts).to('cuda')
                inputs['pixel_values']=inputs['pixel_values'].to(self.torch.bfloat16)
                if not reused:self.vision_cache[feature_key]=self.tracker.get_image_embeddings(inputs['pixel_values'])
                inputs.pop('pixel_values')
                outputs=self.tracker(**inputs,image_embeddings=self.vision_cache[feature_key],multimask_output=body.get('multimask',True))
                predicted=self.tracker_processor.post_process_masks(outputs.pred_masks.float(),inputs['original_sizes'])[0][0]
                scores=outputs.iou_scores[0,0].float()
                found={'masks':predicted,'scores':scores}
            else:
                inputs = self.sam_processor(images=Image.fromarray(rgb), text=text, return_tensors="pt").to("cuda")
                inputs["pixel_values"] = inputs["pixel_values"].to(self.torch.bfloat16)
                if not reused:self.vision_cache[feature_key]=self.sam.get_vision_features(inputs['pixel_values'])
                inputs.pop('pixel_values')
                outputs = self.sam(**inputs,vision_embeds=self.vision_cache[feature_key])
                found = self.sam_processor.post_process_instance_segmentation(
                    outputs, threshold=threshold, target_sizes=[rgb.shape[:2]])[0]
            self.vision_cache.move_to_end(feature_key)
            while len(self.vision_cache)>2:self.vision_cache.popitem(last=False)
            order = found["scores"].argsort(descending=True)[:limit]
            masks = []
            for i in order:
                if float(found['scores'][i])<threshold:continue
                mask = found["masks"][i].detach().cpu().numpy().astype(bool)
                if not mask.any():
                    continue
                ys, xs = np.nonzero(mask)
                buf = BytesIO()
                Image.fromarray(mask.astype(np.uint8)*255).save(buf, format="PNG")
                masks.append({"score": float(found["scores"][i]), "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                              "area": int(mask.sum()), "png_b64": base64.b64encode(buf.getvalue()).decode()})
            return {"masks": masks, "kind": "geometric" if geometric else "text", "h": rgb.shape[0], "w": rgb.shape[1],
                    "ms": round(1000*(time.perf_counter()-t0), 1), "wait_ms": 0,"vision_cache_hit":reused}


def create_app(engine):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    app = FastAPI()

    @app.middleware("http")
    async def size_limit(request: Request, call_next):
        if int(request.headers.get("content-length", "0")) > 16_000_000:
            return JSONResponse({"error": "Request too large"}, status_code=413)
        return await call_next(request)

    @app.get("/health")
    def health():
        return {"ok": True, "model": engine.model_name, "backend": "transformers-bf16",
                "sam3": "text-points-boxes", "max_context_tokens":engine.max_context_tokens,
                "fast_kernels":engine.fast_kernels,"sam3_feature_cache_entries":len(engine.vision_cache),
                "cuda_allocated_bytes": engine.torch.cuda.memory_allocated()}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": engine.model_name, "object": "model"}]}

    def invoke(method, body):
        try:
            return method(body)
        except KeyError as exc:
            return JSONResponse({"error": str(exc).strip("'")}, status_code=404)
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except engine.torch.cuda.OutOfMemoryError:
            engine.torch.cuda.empty_cache()
            return JSONResponse({"error": "GPU out of memory"}, status_code=503)

    # Sync endpoints run in the thread pool; the health endpoint remains responsive during generation.
    @app.post("/v1/chat/completions")
    def chat(body: dict):
        return invoke(engine.chat, body)

    @app.post("/image")
    def upload(body: dict):
        return invoke(engine.upload, body)

    @app.post("/segment")
    def segment(body: dict):
        return invoke(engine.segment, body)
    from .remote_kernel import register_routes
    register_routes(app, Path(".runs/kernels"))
    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--sam3", required=True)
    p.add_argument("--port", type=int, default=18880)
    args = p.parse_args()
    import uvicorn
    engine = Engine(args.model, args.sam3)
    uvicorn.run(create_app(engine), host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
