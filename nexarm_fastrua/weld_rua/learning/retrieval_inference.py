"""Reload adapters for blind replay or forecast an external 32-point observation."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..files import digest, key, read, save
from ..studio.records import Records
from .fast_rua import check_base
from .retrieval_cache import encode_images
from .retrieval_policy import Policy, batch, record, restore
from .state_retrieval import ARMS, Memory, coordinate_frame, metrics, prefix


def load_policy(base, folder, entry, mem):
    net = Policy(base, mem.features.shape[1] + 1).cuda()
    p = folder / f"{entry['arm']}-{int(entry['seed'])}.pt"
    if digest(p) != entry["checkpoint"]:
        raise ValueError("Checkpoint mismatch")
    state = torch.load(p, map_location="cpu", weights_only=True)
    if set(state) != {k for k, v in net.named_parameters() if v.requires_grad}:
        raise ValueError("Adapter keys do not match")
    net.load_state_dict(state, strict=False)
    return net.eval()


@torch.no_grad()
def run(rec, folder, seed, arm, *, frame=None, obs=None):
    data = read(folder / "results.json")
    corpus = rec.work / "agent-runs" / key(data["corpus"])
    if digest(corpus / "graph.json") != data["graph"] or data["schema"] not in {
        "retrieval-v1",
        "retrieval-v2",
    }:
        raise ValueError("Corpus mismatch")
    graph = read(corpus / "graph.json")
    if digest(corpus / "prior.json") != graph["prior_sha256"]:
        raise ValueError("Prior mismatch")
    train = [r for r in graph["rows"] if r["split"] == "train"]
    mem = Memory(
        train,
        read(corpus / "prior.json"),
        graph["kinetic"],
        rhythm=data["schema"] == "retrieval-v2",
    )
    if frame is not None:
        if (
            obs is None
            or not {"xy", "times"} <= set(obs)
            or set(obs) - {"xy", "times", "sha256"}
        ):
            raise ValueError(
                "Only 32 observed xy, times and optional source sha256 accepted"
            )
        with Image.open(frame) as img:
            width, height = img.size
        observed = dict(
            obs, width=width, height=height, sha256=obs.get("sha256", "external")
        )
        coordinate_frame(observed)
        hidden, sha = encode_images(rec.base, [frame])
        if sha != data["base"]:
            raise ValueError("Base changed")
        q = mem.query(observed, arm, seed)
        args = record(q, hidden[0], (mem.keys.mean(0), mem.spread))
        entry = next(v for v in data["runs"] if v["arm"] == arm and v["seed"] == seed)
        net = load_policy(rec.base, folder, entry, mem)
        pred = net(*(a.unsqueeze(0).cuda() for a in args))[0].cpu().numpy()
        return {
            "pred": restore(pred, q["frame"]).tolist(),
            "retrieved": q["trace"],
            "seed": seed,
            "arm": arm,
        }
    cache = torch.load(folder / "frozen.pt", map_location="cpu", weights_only=True)
    if (
        cache["graph"] != data["graph"]
        or cache["base"] != data["base"]
        or check_base(rec.base) != data["base"]
    ):
        raise ValueError("Cache mismatch")
    visual = dict(zip(cache["codes"], cache["hidden"], strict=True))
    val = [prefix(r) for r in graph["rows"] if r["split"] == "validation"]
    if set(mem.sources) & {r["sha256"] for r in val} or {
        (v["arm"], v["seed"]) for v in data["runs"]
    } != {(a, s) for a in ARMS for s in data["seeds"]}:
        raise ValueError("Invalid holdout or incomplete training")
    delta = []
    interventions = []
    for v in data["runs"]:
        net = load_policy(rec.base, folder, v, mem)
        x, frames, traces = batch(val, mem, visual, v["arm"], v["seed"], False)
        y = net(*x).cpu().numpy()
        # Intervene downstream of retrieval. Keep the chosen paths and their
        # weights fixed and suppress exactly one input to the learned policy.
        if v["arm"] == "real":
            path_only = net(*x[:4], torch.zeros_like(x[4])).cpu().numpy()
            guide_only = net(*x[:3], torch.zeros_like(x[3]), x[4]).cpu().numpy()
            for ref, r, f, only_path, only_guide in zip(
                data["references"], val, frames, path_only, guide_only, strict=True
            ):
                if ref["code"] != r["code"]:
                    raise ValueError("Misaligned intervention")
                # Future coordinates are only supplied to the evaluator.
                target = dict(r, xy=ref["xy"], times=ref["times"])
                interventions.append(
                    {
                        "seed": v["seed"],
                        "code": r["code"],
                        "pathOnly": metrics(target, restore(only_path, f)),
                        "guideOnly": metrics(target, restore(only_guide, f)),
                    }
                )
        for ref, r, f, p, tr in zip(v["rows"], val, frames, y, traces, strict=True):
            logged = [{"rhythm": None} | item for item in ref["retrieved"]]
            if r["code"] != ref["code"] or logged != tr:
                raise ValueError("Retrieval trace mismatch")
            delta.append(float(np.max(np.abs(restore(p, f) - ref["pred"]))))
        del net
    if not np.isfinite(delta).all() or max(delta) > 1e-5:
        raise ValueError("Replay mismatch")
    return {
        "runs": len(data["runs"]),
        "windows": len(delta),
        "max_error": max(delta),
        "study": digest(folder / "results.json"),
        "interventions": interventions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--frame", type=Path)
    parser.add_argument("--observed", type=Path)
    parser.add_argument("--arm", choices=ARMS, default="real")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.frame) != bool(args.observed):
        parser.error("--frame and --observed must be used together")
    out = run(
        Records(),
        args.folder,
        args.seed,
        args.arm,
        frame=args.frame,
        obs=read(args.observed) if args.observed else None,
    )
    save(args.out, out)
    print(args.out)
