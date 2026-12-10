"""Download public ModelScope checkpoints with resumable ranges and SHA-256 checks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import quote

import httpx


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def request(client, url):
    for attempt in range(5):
        try:
            r = client.get(url)
            r.raise_for_status()
            return r
        except httpx.HTTPError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--metadata-only", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_file = args.output/".model-manifest.json"
    with httpx.Client(timeout=120, follow_redirects=True, trust_env=False) as client:
        if args.verify_only:
            manifest = json.loads(manifest_file.read_text())
            if manifest["repo"] != args.repo:
                raise ValueError("Checkpoint source mismatch")
        else:
            data = request(client, f"https://modelscope.cn/api/v1/models/{args.repo}/repo/files?Recursive=true").json()
            if data.get("Code") != 200:
                raise RuntimeError(f"ModelScope file listing failed: {data.get('Message')}")
            files = [f for f in data["Data"]["Files"] if f["Type"] == "blob" and f["Path"] != "sam3.pt"]
            manifest = {"repo": args.repo, "files": [{k: f.get(k) for k in ("Path", "Size", "Sha256", "Revision")} for f in files]}
            manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for item in manifest["files"]:
            relative = Path(item["Path"])
            target = (args.output/relative).resolve()
            if not target.is_relative_to(args.output.resolve()):
                raise ValueError("Unsafe model file path")
            if args.metadata_only and item["Size"] > 100_000_000:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if not args.verify_only:
                url = f"https://modelscope.cn/models/{args.repo}/resolve/{quote(item['Revision'], safe='')}/{quote(item['Path'])}"
                if item["Size"] > 100_000_000:
                    if not shutil.which("aria2c"):
                        raise RuntimeError("Install aria2c for resumable model downloads")
                    subprocess.run(["aria2c", "--async-dns=false", "--disable-ipv6=true", "--retry-wait=5",
                                    "--max-tries=20", "-x16", "-s16", "-k8M", "-c", "--file-allocation=none",
                                    "--auto-file-renaming=false", "--summary-interval=60",
                                    "-d", str(target.parent), "-o", target.name, url], check=True)
                elif not target.exists() or sha256(target) != item["Sha256"]:
                    temporary = target.with_suffix(target.suffix+".part")
                    temporary.write_bytes(request(client, url).content)
                    temporary.replace(target)
            if not target.is_file() or target.stat().st_size != item["Size"] or sha256(target) != item["Sha256"]:
                raise RuntimeError(f"Checkpoint failed size/SHA-256 verification: {item['Path']}")
            print("Verified", item["Path"], flush=True)
    if not args.metadata_only:
        (args.output/".verified.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
