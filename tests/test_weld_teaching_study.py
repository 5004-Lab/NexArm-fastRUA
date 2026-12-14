"""Deterministic checks for source isolation and window scoring."""

import numpy as np
import pytest

from nexarm_fastrua.weld_rua.experience.kinematics import decompose, profile
from nexarm_fastrua.weld_rua.experience.teaching_corpus import (
    assign,
    make_prior,
    resample,
)
from nexarm_fastrua.weld_rua.learning.state_retrieval import prefix
from nexarm_fastrua.weld_rua.learning.teaching_memory import TeachingMemory, scramble
from nexarm_fastrua.weld_rua.learning.teaching_report import paired


def trace(hz, i=1):
    t = np.linspace(0, 8, 64)
    xy = np.column_stack((t * (i + 3), 4 * np.sin(2 * np.pi * t * hz)))
    return t, xy


def test_long_slow_motion_does_not_become_high_frequency():
    t, xy = trace(0.4)
    p = profile(t, xy, 0.01)
    assert p["turns"] >= 5 and p["rhythm"] == "低频往复"
    assert profile(t / 2, xy, 0.01)["rhythm"] == "高频往复"
    xy[:, 1] *= 0.01
    assert profile(t, xy, 0.1)["rhythm"] == "连续推进"


def test_no_future_samples_in_smoothing():
    t, xy = trace(0.4)
    q = np.column_stack([t, xy])
    before = resample(q, xy)[1][:32]
    xy[32:] += 20
    np.testing.assert_array_equal(before, resample(q, xy)[1][:32])


def test_source_split_stable_and_duplicates_linked():
    fp = ["a5" * 8, "58" * 8, "73" * 8]
    items = [{"sha256": str(i), "hashes": fp if i < 2 else []} for i in range(100)]
    g, s = assign(items, {"0"})
    assert s["0"] == s["1"] == "train" and g["0"] == g["1"]
    assert set(s.values()) == {"train", "validation", "test"}
    assert (g, s) == assign(items[::-1], {"0"})


def test_source_disjoint_graph_permutation_and_query():
    rows = []
    for i in range(15):
        t, xy = trace(0.15 + 0.05 * i, i)
        rows.append(
            {
                "code": str(i),
                "sha256": str(i // 2),
                "xy": (0.25 + xy / 512).tolist(),
                "times": t.tolist(),
                "width": 512,
                "height": 512,
                "split": "train",
                "mode": "周期摆动",
                "concept": {
                    "move": "周期摆动",
                    "scene": "局部操作区",
                    "intent": "方向未明",
                    "boundary": "持续移动占优",
                },
            }
        )
    hmm = decompose(rows, steps=3)
    graph = make_prior(rows)
    mem = TeachingMemory(rows, graph, hmm)
    assignment = scramble(mem.sources, 42)
    assert set(assignment) == set(range(len(rows)))
    assert all(mem.sources[i] != mem.sources[j] for i, j in enumerate(assignment))
    for arm in ["real", "shuffled", "none"]:
        q = mem.query(prefix(rows[0]), arm, 42)
        assert len(q["trace"]) == (0 if arm == "none" else 3)
        assert np.isfinite(q["guide"]).all()
        for x in q["trace"]:
            i, j = int(x["key"]), int(x["path"])
            assert mem.sources[i] != "0" and mem.sources[j] != "0"
            assert i == j if arm == "real" else assignment[i] == j
    rows[0]["split"] = "test"
    with pytest.raises(ValueError):
        make_prior(rows)


def test_bands_pair_videos_and_not_windows():
    refs = [{"source": x} for x in "aab"]
    runs = [
        {
            "arm": k,
            "rows": [
                {"metrics": {"ade": v}}
                for v in ([2, 2, 6] if k == "real" else [3, 3, 9])
            ],
        }
        for k in ("real", "none", "shuffled")
    ]
    reported = paired(runs, refs)["ade"]["none"]
    assert reported == {"delta": 2, "lo": 1, "hi": 3, "wins": 2, "n": 2}
