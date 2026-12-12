"""File contract shared by the CLI, trainer and read-only study viewer."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from .. import ROOT

STUDY = ROOT / "research/WELD-001"
DEFAULT = STUDY / "09_weld_rua"
VERSION = "weld-rua/1"
ARTIFACTS = {
    "plan": "collection-template.csv",
    "track": "track-template.csv",
    "curves": "trajectories.csv",
    "evidence": "evidence.jsonl",
    "history": "history.json",
    "index": "video-ledger.jsonl",
    "results": "results.json",
    "bundle": "WLD-records.zip",
    "manifest": "manifest.json",
}


def key(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,90}", value):
        raise ValueError("Invalid study ID")
    return value


def inside(folder: Path, child: str) -> Path:
    target = (folder / child).resolve()
    if not target.is_relative_to(folder.resolve()):
        raise ValueError("File outside the study")
    return target


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def save(path: Path, value, *, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(encode(item) + "\n" for item in value) if lines else encode(value) + "\n"
    # The same training record must hash identically under Windows and Linux.
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as f:
        f.write(text)
    os.replace(f.name, path)


def load_rows(path: Path):
    return [json.loads(s) for s in path.read_text("utf-8").splitlines() if s.strip()]


def require_new(path: Path):
    if path.exists():
        raise FileExistsError(f"该版本已存在，请使用新的版本号 {path}")
    path.mkdir(parents=True)
