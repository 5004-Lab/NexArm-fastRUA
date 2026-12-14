"""Invariants of the state-dependent retriever and blind forecast metrics."""

import numpy as np
import pytest

from nexarm_fastrua.weld_rua.learning.state_retrieval import (
    RELATIONS,
    Memory,
    coordinate_frame,
    metrics,
    permute,
    physical,
    prefix,
)


def motion(i):
    t = np.arange(64) / 8
    xy = np.column_stack([0.03 * t, 0.015 * np.sin(t * (i + 3))])
    return {
        "code": str(i),
        "sha256": str(i // 3),
        "split": "train",
        "width": 640,
        "height": 360,
        "times": t.tolist(),
        "xy": xy.tolist(),
    }


def bank():
    rows = [motion(i) for i in range(9)]
    hmm = {
        "training": [r["code"] for r in rows],
        "center": [0] * 4,
        "scale": [1] * 4,
        "parameters": [
            np.ones(4) / 4,
            np.ones((4, 4)) / 4,
            np.zeros((4, 4)),
            np.ones((4, 4)),
        ],
    }
    prior = {
        "nodes": [{"id": c, "name": c} for c in RELATIONS],
        "edges": [
            {"code": r["code"], "split": "train", "relation": c, "target": c}
            for r in rows
            for c in RELATIONS
        ],
    }
    return Memory(rows, prior, hmm, rhythm=True)


def test_state_controls_memory_without_future_or_source_leakage():
    m = bank()
    row = motion(0)
    x = m.query(prefix(row), "real", 17)
    assert all(int(t["path"]) >= 3 and t["key"] == t["path"] for t in x["trace"])
    assert sum(t["weight"] for t in x["trace"]) == pytest.approx(1.0)
    row["xy"][32:] = [[100, -200]] * 32
    row["times"][32:] = [0] * 32
    assert x["trace"] == m.query(prefix(row), "real", 17)["trace"]
    assert x["trace"] != m.query(prefix(motion(2)), "real", 17)["trace"]
    with pytest.raises(ValueError):
        m.query(row, "real", 17)
    dummy = m.query(prefix(row), "none", 17)
    assert (
        dummy["trace"] == [] and not dummy["graph"].any() and not dummy["guide"].any()
    )
    out = m.query(prefix(row), "shuffled", 17)
    assert all(t["key"] != t["path"] and int(t["path"]) >= 3 for t in out["trace"])


def test_assignment_is_a_fixed_within_source_permutation():
    src = ["x", "y", "y", "x", "y", "x", "x"]
    idx = permute(src, 42)
    assert sorted(idx) == list(range(len(src)))
    assert np.array_equal(idx, permute(src, 42))
    assert all(i != j and src[i] == src[j] for i, j in enumerate(idx))
    with pytest.raises(ValueError):
        permute(["x", "x", "y"], 42)


def test_frequency_in_hz_and_dwell_in_seconds():
    row = motion(3)
    future = row["xy"][32:]
    assert all(value == pytest.approx(0.0) for value in metrics(row, future).values())
    result = physical(row, future)
    assert result["frequency"] == pytest.approx(1.0, abs=0.15)
    assert result["amplitude"] > 0
    stop = physical(row, [row["xy"][31]] * 32)
    assert stop["frequency"] == 0 and stop["dwell"] == pytest.approx(4.0)
    x = prefix(row)
    x["times"][10] = x["times"][9]
    with pytest.raises(ValueError):
        coordinate_frame(x)
