"""Read the installed console's exact model without opening its serial controller."""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path

import numpy as np


@lru_cache(maxsize=2)
def load_model(source):
    root = Path(source).resolve()
    files = [root/"nexarm/kinematics.py", root/"src/joints.json", root/"src/workcell.json", root/"public/model/nexarm.urdf"]
    digest = hashlib.sha256()
    for p in files:
        digest.update(p.read_bytes())
    spec = importlib.util.spec_from_file_location("nexarm_fastrua_console_kinematics", files[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, digest.hexdigest()


def model_poses(state, source, native=None):
    if native is not None:
        return {"firmware_tcp":native.pose(state).tolist()},native.signature
    feedback = state.get("feedback")
    if not isinstance(feedback, list) or len(feedback) != 6:
        raise ValueError("Six actual encoder readings are required for wrist camera geometry")
    model, signature = load_model(str(Path(source).resolve()))
    links = model.transforms([v[0] for v in feedback])
    poses = {}
    for link in ("link4", "gripper_link"):
        position_mm, rotation = links[link]
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = rotation, np.asarray(position_mm)/1000
        poses[link] = t.tolist()
    return poses, signature
