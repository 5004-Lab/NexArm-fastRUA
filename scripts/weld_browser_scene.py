"""Build the local viewer's UR5e geometry from the installed MJCF. No robot I/O."""
import gzip
import json
import os
import sys
from pathlib import Path
import numpy as np
from mujoco_twin_daemon import UR5_ROOT, WELD_MODES, MuJoCoTwinBridge, mujoco


def package(path, obj):
    blob = json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(blob, compresslevel=5, mtime=0))
    os.replace(tmp, path)


def arr(values):
    return np.around(np.asarray(values, dtype=float), 8).tolist()


def geometry(dest):
    model = mujoco.MjModel.from_xml_path(str(UR5_ROOT / "vendor/mujoco_menagerie/universal_robots_ur5e/welding_scene.xml"))
    bodies, geoms, meshes = [], [], {}
    for i in range(model.nbody):
        b = model.body(i)
        info = dict(name=b.name, parent=int(model.body_parentid[i]), pos=arr(b.pos), rot=arr(b.quat))
        if model.body_jntnum[i]:
            j = int(model.body_jntadr[i])
            assert model.body_jntnum[i] == 1 and np.allclose(model.jnt_pos[j], 0)
            assert model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
            info.update(joint=j, axis=arr(model.jnt_axis[j]), ref=float(model.qpos0[model.jnt_qposadr[j]]))
        bodies.append(info)
    for i in range(model.ngeom):
        g = model.geom(i)
        kind = int(model.geom_type[i])
        if kind == 0 or model.geom_group[i] in [3, 4]:
            continue
        mat = model.geom_matid[i]
        color = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[i]
        item = dict(b=int(model.geom_bodyid[i]), kind=kind, pos=arr(g.pos), rot=arr(g.quat), size=arr(g.size), rgb=arr(color[:3]))
        if kind == 7:
            k = int(model.geom_dataid[i])
            item["mesh"] = k
            va, fa = model.mesh_vertadr[k], model.mesh_faceadr[k]
            v = model.mesh_vert[va:va+model.mesh_vertnum[k]]
            f = model.mesh_face[fa:fa+model.mesh_facenum[k]]
            pts, idx = np.unique(np.round(v * 1e5).astype(np.int32), axis=0, return_inverse=True)
            meshes[k] = [pts.ravel().tolist(), idx.ravel()[f].ravel().tolist()]
        geoms.append(item)
    modes = {k: spec["body"] for k,spec in WELD_MODES.items()}
    package(dest / "ur5e-view-v1.gz", dict(bodies=bodies, geoms=geoms, meshes=meshes, modes=modes))


def prime(dest, live, all_modes=False):
    runs = live / "policy-runs"
    path = runs / json.loads((runs / "latest.json").read_text())["id"]
    state = json.loads((path / "state.json").read_text())
    graph = json.loads((live / "agent-runs" / state["corpus"] / "graph.json").read_text())
    rows = {r["code"]:r["xy"] for r in graph["rows"]}
    epoch = state["epoch"]
    pred = "predictions-%s.json" % epoch
    ctrl = {r["code"]:r["pred"] for r in json.loads((path / "control" / pred).read_text())["rows"]}
    bench = json.loads((path / "benchmarks.json").read_text())
    sim = MuJoCoTwinBridge()
    bundle = {}
    for r in json.loads((path / pred).read_text())["rows"]:
        code = r["code"]
        tracks = dict(pred=r["pred"], target=rows[code][32:], control=ctrl[code])
        for k,name in [('flow','ConditionalFlow'),('vlm','Qwen3VL_ZeroShot'),('transformer','Transformer')]:
            tracks[k] = next(o["pred"] for o in bench[name]["rows"] if o["code"] == code)
        bundle[code] = dict(tracks=tracks, observed=rows[code][:32])
    for seam in WELD_MODES if all_modes else ["groove_full"]:
        results = {}
        for code, entry in bundle.items():
            packet = sim.load_and_simulate(dict(code=code, **entry, seam=seam))
            results[code] = dict(**entry, packet=packet)
        suffix = "" if seam == "groove_full" else "-" + seam
        package(dest / ("ur5e-paths" + suffix + "-v1.gz"), results)
        print("cached", path.name, seam, len(results), flush=True)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    geometry(dest)
    if len(sys.argv) > 2:
        prime(dest, Path(sys.argv[2]), "--all-modes" in sys.argv[3:])
