"""Pin the HF snapshot, check every byte, then convert locally without uploading images or weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SPEC = json.loads(Path(__file__).with_name("lento-manifest.json").read_text())


def digest(path, size=None, oid=None):
    git_blob = oid is not None and len(oid) == 40
    h = hashlib.sha1(f"blob {size}\0".encode()) if git_blob else hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def complete(source, name, size):
    path = source / name
    return (path.is_file() and not (source / (name + ".aria2")).exists()
            and path.stat().st_size == size)


def snapshot(source, endpoint, wait):
    source.mkdir(parents=True, exist_ok=True)
    missing = lambda: [n for n, (size, _) in SPEC["files"].items() if not complete(source, n, size)]
    if wait:
        while names := missing():
            print(f"Waiting for {len(names)} files", flush=True)
            time.sleep(20)
    elif names := missing():
        lines = []
        for name in names:
            _, oid = SPEC["files"][name]
            lines.extend([f"{endpoint.rstrip('/')}/{SPEC['repo']}/resolve/{SPEC['revision']}/{name}",
                          f"  out={name}"])
            if len(oid) == 64:
                lines.append("  checksum=sha-256=" + oid)
        subprocess.run(["aria2c", "-c", "-j5", "-x6", "-s6", "--max-tries=15", "--retry-wait=5",
                        "--file-allocation=none", "--auto-file-renaming=false", "-i", "-"],
                       input="\n".join(lines) + "\n", text=True, cwd=source, check=True)
    for name, (size, oid) in SPEC["files"].items():
        if not complete(source, name, size) or digest(source / name, size, oid) != oid:
            raise ValueError(f"Integrity check failed: {name}")
    print("Verified snapshot", SPEC["revision"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--llama", type=Path, required=True)
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--wait", action="store_true", help="wait for an existing aria2 transfer")
    args = p.parse_args()
    os.umask(0o077)
    source = args.models.resolve() / "Lento-1.0"
    dest = args.models.resolve() / "Lento-1.0-GGUF"
    llama = args.llama.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    snapshot(source, args.endpoint, args.wait)
    env = dict(os.environ, OMP_NUM_THREADS="6", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1")
    convert = [sys.executable, str(llama / "convert_hf_to_gguf.py"), str(source)]
    vision = dest / "mmproj-Lento-1.0-F16.gguf"
    text = dest / "Lento-1.0-Q4_K_M.gguf"
    work = dest / ".build"
    work.mkdir(exist_ok=True)
    dense = work / "Lento-1.0-BF16.gguf"
    subprocess.run([*convert, "--mmproj", "--outtype", "f16", "--outfile", str(work / vision.name)],
                   check=True, env=env)
    subprocess.run([*convert, "--outtype", "bf16", "--outfile", str(dense)], check=True, env=env)
    subprocess.run([str(llama / "build/bin/llama-quantize"), str(dense),
                    str(work / text.name), "Q4_K_M", "24"], check=True, env=env)
    checks = {p.name: digest(work / p.name) for p in (text, vision)}
    for path in (text, vision):
        (work / path.name).replace(path)
    manifest = dict(repo=SPEC["repo"], revision=SPEC["revision"], sha256=checks)
    (work / "verified.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (work / "verified.json").replace(dest / "verified.json")
    dense.unlink()
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
