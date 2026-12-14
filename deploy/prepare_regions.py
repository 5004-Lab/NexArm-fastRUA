"""Install or verify the official FastSAM and SigLIP2 files before enabling them."""
import argparse
import json
from pathlib import Path
import subprocess
from prepare_molmo import LOCK, fetch, sha

REPO = "google/siglip2-base-patch16-224"
URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-x.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    detector = args.models / "FastSAM/FastSAM-x.pt"
    matcher = args.models / REPO.split("/")[1]
    for folder in (detector.parent, matcher):
        folder.mkdir(parents=True, exist_ok=True)
    if not args.local_only and not detector.is_file():
        partial = detector.with_suffix(".pt.part")
        subprocess.run(["curl", "-fsSL", "--retry", "4", URL, "-o", str(partial)], check=True)
        if sha(partial) != LOCK["FastSAM-x.pt"]:
            raise ValueError("Invalid FastSAM download")
        partial.replace(detector)
    if detector.stat().st_size != 144972346 or (detector.parent / "FastSAM-x.pt.aria2").exists():
        raise ValueError("Incomplete FastSAM checkpoint")
    digest = sha(detector)
    if digest != LOCK["FastSAM-x.pt"]:
        raise ValueError("Invalid FastSAM digest")
    for name, (_, expected) in LOCK[REPO].items():
        if not args.local_only:
            fetch(REPO, matcher / name, 4)
        if (matcher / (name + ".aria2")).exists() or sha(matcher / name) != expected:
            raise ValueError("Invalid SigLIP2 file " + name)
    temp = matcher / "manifest.tmp"
    temp.write_text(json.dumps({"detector_sha256":digest}))
    temp.replace(matcher / "verified.json")


if __name__ == "__main__":
    main()
