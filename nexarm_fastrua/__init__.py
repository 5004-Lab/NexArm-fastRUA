"""NexArm integration for the upstream Fast-RUA code agent."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "upstream" / "Fast-RUA"


def enable_upstream():
    source = UPSTREAM / "harness" / "src"
    if not (source / "rua_harness").is_dir():
        raise RuntimeError("Run git submodule update --init --depth 1 before using Fast-RUA")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
