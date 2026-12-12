"""A small typed ontology with numeric, time-addressable evidence."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from ..files import save
from .motion import FEATURES, PHASES, SCALE, N, change, feature_mask, features

CLASSES = ("object", "context", "phase", "primitive", "feature", "experience")
RELATIONS = ("presents", "applies_in", "triggers", "modulates", "measured_by", "changes")
MOTIONS = ("advance", "weave", "weave", "pause", "lift", "orient", "orient")
GEOMETRIES = ("straight", "diagonal", "arc", "s_curve", "ring")
CONDITIONS = ("uniform", "width_step", "curvature_step")
ONTOLOGY = {
    "classes": CLASSES,
    "conditions": CONDITIONS,
    "phases": PHASES,
    "domains": {
        "presents": ("object", "context"),
        "applies_in": ("experience", "phase"),
        "triggers": ("context", "experience"),
        "modulates": ("experience", "primitive"),
        "measured_by": ("primitive", "feature"),
        "changes": ("experience", "feature"),
    },
    "units": dict(zip(FEATURES, ("L/T", "L", "cycles/T", "fraction", "L", "rad", "rad"))),
    "normalization": "L = full seam length, T = elapsed duration. Observed levels and paired changes are separate.",
}


def validate_pairs(rows):
    """The split is a property of a source/worker, never of a frame."""
    by_pair, owners, ids, data = defaultdict(dict), {}, set(), set()
    intervals = defaultdict(list)
    for row in rows:
        if row["id"] in ids or row["side"] not in ("A", "B") or row["side"] in by_pair[row["pair"]]:
            raise ValueError("重复示范或配对成员")
        ids.add(row["id"])
        if row["split"] not in ("train", "val", "test"):
            raise ValueError("缺少训练分组")
        for column in ("operator", "group", "source_hash"):
            k = column, row[column]
            if owners.setdefault(k, row["split"]) != row["split"]:
                raise ValueError("同一来源或焊工跨集合 " + column)
        if row["kind"] not in ("simulation", "expert") or row["geometry"] not in GEOMETRIES:
            raise ValueError("无效来源或几何")
        if row["kind"] == "expert" and (not row.get("reviewer") or not row.get("reviewed")):
            raise ValueError("未审核的示范")
        if row["kind"] == "expert":
            lo, hi = row.get("source_span", (0.0, float("inf")))
            same = intervals[row["source_hash"]]
            if not 0 <= lo < hi or any(lo < y and x < hi for x, y in same):
                raise ValueError("同一原片重复或时间区间重叠")
            same.append((lo, hi))
        if row["condition"] not in CONDITIONS or (row["side"] == "A") != (
            row["condition"] == "uniform"
        ):
            raise ValueError("条件编码错误")
        if (
            not 0.05 < row["region"][0] < row["region"][1] < 0.95
            or not 0 < row["duration"] < float("inf")
            or not 0 < row["seam_mm"] <= 10000
        ):
            raise ValueError("示范作用区间或时长无效")
        if (
            np.shape(row["q"]) != (N, 5)
            or not np.isfinite(row["q"]).all()
            or len(row["mask"]) != 5
            or not all(isinstance(x, bool) for x in row["mask"])
            or not all(row["mask"][:2])
        ):
            raise ValueError("无效轨迹或掩码")
        data.add(row["kind"])
        by_pair[row["pair"]][row["side"]] = row
    if len(data) != 1:
        raise ValueError("禁止混合仿真与人工示范")
    for pid, sides in by_pair.items():
        if len(sides) != 2:
            raise ValueError("缺失配对成员 " + pid)
        a, b = sides["A"], sides["B"]
        for col in ("operator", "split", "geometry", "region", "pair", "kind", "process", "seam_mm"):
            if a[col] != b[col]:
                raise ValueError(f"{pid} 的 {col} 不一致")
        if a["kind"] == "expert" and a["q"] == b["q"]:
            raise ValueError("同一记录不能充当一对人工示范")
    return [(pair["A"], pair["B"]) for pair in by_pair.values()]


def measure(pairs):
    rows = [row for pair in pairs for row in pair]
    q = torch.tensor([r["q"] for r in rows], dtype=torch.float32)
    regions = torch.tensor([r["region"] for r in rows])
    mask = feature_mask(torch.tensor([r["mask"] for r in rows], dtype=torch.bool))
    f = features(q, regions)
    d = change(f)
    evidence = []
    for i, (a, b) in enumerate(pairs):

        def observed(x, i=i):
            return [round(float(v), 7) if m else None for v, m in zip(x, mask[2 * i] & mask[2 * i + 1])]

        evidence.append(
            {
                "pair": a["pair"],
                "operator": a["operator"],
                "kind": a["kind"],
                "split": a["split"],
                "geometry": a["geometry"],
                "condition": b["condition"],
                "region": b["region"],
                "clips": [a["id"], b["id"]],
                "times": [[[ev["start"], ev["end"]] for ev in r["events"]] for r in (a, b)],
                "evidence": [
                    {
                        "id": r["id"],
                        "source_hash": r["source_hash"],
                        "description": r["description"],
                        "reason": r.get("reason"),
                        "reviewed": r.get("reviewed", False),
                    }
                    for r in (a, b)
                ],
                "A": observed(d[2 * i]),
                "B": observed(d[2 * i + 1]),
                "delta": observed(d[2 * i + 1] - d[2 * i]),
            }
        )
    return evidence


def prior(evidence, row):
    """No access to target motion. During training exclude the entire current operator."""
    bank = [
        e
        for e in evidence
        if e["split"] == "train"
        and e["kind"] == row["kind"]
        and e["operator"] != row["operator"]
        and (row["condition"] == "uniform" or e["condition"] == row["condition"])
    ]
    differences, weights = [], []
    for j, scale in enumerate(SCALE):
        field = "A" if row["condition"] == "uniform" else "delta"
        values = [r[field][j] for r in bank if r[field][j] is not None]
        if not values:
            differences.append(0.0)
            weights.append(0.0)
            continue
        median = float(np.median(values))
        mad = float(np.median(np.abs(np.asarray(values) - median)))
        differences.append(median)
        # Support is not a calibrated probability.
        weights.append(round((len(values) / (len(values) + 3)) / (1 + mad / scale), 5))
    return {
        "delta": differences,
        "support": weights,
        "count": len(bank),
        "sources": sorted({e["operator"] for e in bank}),
    }


def graph(row, knowledge):
    """One graph per query. Values come exclusively from the training bank."""
    nodes = [
        ("object", row["geometry"]),
        ("context", row["condition"]),
        ("phase", "during"),
        ("experience", "response"),
    ]
    edges = [(0, "presents", 1), (1, "triggers", 3), (3, "applies_in", 2)]
    for primitive in dict.fromkeys(MOTIONS):
        edges.append((3, "modulates", len(nodes)))
        nodes.append(("primitive", primitive))
    for name, primitive in zip(FEATURES, MOTIONS):
        i = nodes.index(("primitive", primitive))
        edges.extend([(i, "measured_by", len(nodes)), (3, "changes", len(nodes))])
        nodes.append(("feature", name))
    return dict(id=row["id"], nodes=nodes, edges=edges, region=row["region"], **knowledge)


NODE_NAMES = (
    list(GEOMETRIES)
    + list(CONDITIONS)
    + ["during", "response"]
    + list(dict.fromkeys(MOTIONS))
    + list(FEATURES)
)
INPUT_SIZE = len(CLASSES) + len(NODE_NAMES) + 4


def tensors(g):
    n = len(g["nodes"])
    x = torch.zeros(n, INPUT_SIZE)
    adj = torch.zeros(2 * len(RELATIONS), n, n)
    for i, (cls, name) in enumerate(g["nodes"]):
        x[i, CLASSES.index(cls)] = 1
        x[i, len(CLASSES) + NODE_NAMES.index(name)] = 1
        if cls == "feature":
            j = FEATURES.index(name)
            x[i, -4:-2] = torch.tensor([g["delta"][j] / SCALE[j], g["support"][j]])
        if cls == "experience":
            x[i, -2:] = torch.tensor(g["region"])
    for u, rel, v in g["edges"]:
        r = RELATIONS.index(rel)
        adj[r, v, u] = 1
        adj[r + len(RELATIONS), u, v] = 1
    return x, adj / adj.sum(-1, keepdim=True).clamp_min(1)


def export(rows, out):
    pairs = validate_pairs(rows)
    evidence = measure(pairs)
    graphs = [graph(row, prior(evidence, row)) for row in rows]
    save(out / "ontology.json", ONTOLOGY)
    save(out / "relations.jsonl", evidence, lines=True)
    save(out / "graphs.jsonl", graphs, lines=True)
    save(out / "demonstrations.jsonl", rows, lines=True)
    return pairs, graphs
