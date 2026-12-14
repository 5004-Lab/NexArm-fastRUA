"""Hash-checked, shard-at-a-time Molmo2 weight-only quantization for CPU inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import threading

import numpy as np
import requests
from safetensors import safe_open
from safetensors.numpy import save_file

REPO = "allenai/Molmo2-8B"
LOCK = json.loads(Path(__file__).with_name("perception-lock.json").read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(repo, path, jobs, rate=0, rate_file=None):
    total, expected = LOCK[repo][path.name]
    if path.exists() and sha(path) == expected:
        return
    temp = path.with_suffix(path.suffix + ".part")
    chunk = 16 << 20
    throttle = threading.Lock()
    next_read = time.monotonic()
    recheck = next_read
    with temp.open("wb") as f:
        f.truncate(total)

    def download(start):
        nonlocal next_read, rate, recheck
        end = min(start + chunk, total) - 1
        url = f"https://www.modelscope.cn/models/{repo}/resolve/master/{path.name}"
        for attempt in range(8):
            try:
                with requests.get(url, headers={"Range":f"bytes={start}-{end}"}, timeout=(15, 90),
                                  stream=True) as r, temp.open("r+b") as dst:
                    if r.status_code == 206:
                        if r.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                            raise ValueError("wrong range")
                    elif not (r.status_code == 200 and total <= chunk):
                        raise ValueError(f"HTTP {r.status_code}")
                    dst.seek(start)
                    for block in r.iter_content(512 << 10):
                        if dst.tell()+len(block) > end+1:
                            raise ValueError("oversized response")
                        dst.write(block)
                        if rate or rate_file:
                            with throttle:
                                if rate_file and time.monotonic() >= recheck:
                                    recheck = time.monotonic() + 2
                                    try:
                                        rate = float(rate_file.read_text().strip())
                                    except (OSError, ValueError):
                                        pass
                                if rate > 0:
                                    next_read = max(next_read, time.monotonic()) + len(block) / (rate * 1e6)
                                    time.sleep(max(0, next_read - time.monotonic()))
                    if dst.tell() != end+1:
                        raise ValueError("incomplete range")
                    return
            except (ValueError, requests.RequestException) as exc:
                if attempt == 7:
                    raise RuntimeError(f"Range failed: {path.name} at {start}") from exc
                time.sleep(2+attempt)

    with ThreadPoolExecutor(jobs) as pool:
        for i, _ in enumerate(pool.map(download, range(0, total, chunk)), 1):
            if i % 16 == 0:
                print(path.name, min(total, i*chunk), "/", total, flush=True)
    if sha(temp) != expected:
        raise ValueError(f"Hash mismatch for {path.name}")
    temp.replace(path)


def quantize(source, dest):
    tensors = {}
    with safe_open(source, framework="numpy") as reader:
        for name in reader.keys():
            slab = reader.get_slice(name)
            shape = slab.get_shape()
            if len(shape) == 2 and (name.startswith("model.transformer.blocks.") or name == "lm_head.weight"):
                q = np.empty(shape, dtype=np.int8)
                scale = np.empty(shape[0], dtype=np.float32)
                for i in range(0, shape[0], 512):
                    w = slab[i:min(shape[0], i+512)].astype(np.float32)
                    s = np.maximum(np.max(np.abs(w), axis=1) / 127, 1e-10)
                    scale[i:i+512] = s
                    q[i:i+512] = np.rint(w / s[:,None]).clip(-127,127).astype(np.int8)
                tensors[name] = q
                tensors[name+".scale"] = scale
            else:
                value = reader.get_tensor(name)
                tensors[name] = value.astype(np.float16) if value.dtype == np.float32 and value.ndim > 1 else value
    temp = dest.with_suffix(".tmp")
    save_file(tensors, str(temp))
    temp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--rate", type=float, default=0, help="limit MB/s, 0 for unlimited")
    parser.add_argument("--rate-file", type=Path, help="read an updated numeric MB/s from this local file")
    parser.add_argument("--weights-only", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    source = args.models / "Molmo2-8B"
    dest = args.models / "Molmo2-8B-INT8"
    for path in (source, dest):
        path.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for name in sorted(LOCK[REPO], reverse=True):
        src = source / name
        if args.weights_only and not name.endswith(".safetensors"):
            continue
        if not args.local_only:
            fetch(REPO, src, args.jobs, args.rate, args.rate_file)
        elif sha(src) != LOCK[REPO][name][1]:
            raise ValueError(f"Hash mismatch: {name}")
        if name.endswith(".safetensors"):
            target = dest / name
            quantize(src, target)
            hashes[name] = sha(target)
            print(name, "INT8", hashes[name], flush=True)
            (dest / "progress.json").write_text(json.dumps(hashes, indent=2))
    (dest / "verified.json").write_text(json.dumps(hashes, indent=2))
