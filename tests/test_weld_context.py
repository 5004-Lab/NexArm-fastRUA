"""Checks that the forecasting path only consumes observations before each issued point."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nexarm_fastrua.weld_rua.learning.context_memory import (
    CUTS,
    EVAL,
    available,
    encode,
    neighbors,
)
from nexarm_fastrua.weld_rua.learning.context_policy import (
    ContextPolicy,
    batch,
    permutation,
)
from nexarm_fastrua.weld_rua.learning.context_study import reliability, roll
from nexarm_fastrua.weld_rua.learning.episode_detail import texture


def group(n):
    rng = np.random.default_rng(1)
    rows = [
        {
            "times": np.arange(64) / 8,
            "width": 360,
            "height": 640,
            "xy": rng.normal(size=(64, 2)).cumsum(0) * 0.01,
            "code": str(i),
            "sha256": str(i // 2),
        }
        for i in range(n)
    ]
    visual = {
        r["code"]: torch.tensor(rng.normal(size=4), dtype=torch.float32) for r in rows
    }
    hmm = {
        "parameters": [
            np.full(4, 0.25),
            np.full((4, 4), 0.25),
            rng.normal(size=(4, 4)),
            np.ones((4, 4)),
        ],
        "center": np.zeros(4),
        "scale": np.ones(4),
    }
    return rows, visual, hmm


def test_scheduled_points_are_last_available_and_stabilization_is_frozen():
    pts = np.column_stack([np.arange(64), np.ones((64, 4)), np.zeros(64)])
    pts[:, 3:5] = 3
    pts[17:, 5] = 1
    xy, idx, flag = available(pts, np.arange(64) + 0.6, [10, 10])
    np.testing.assert_equal(idx, np.arange(64))
    assert not flag
    np.testing.assert_allclose(xy, 0.1)


def test_forecast_and_reliability_exclude_unseen_positions():
    rows, visual, hmm = group(28)
    bank = encode(rows, CUTS, visual, hmm, "cpu", targets=True)
    net = ContextPolicy(26).eval()

    def get():
        q = neighbors(bank, encode(rows[:1], EVAL, visual, hmm, "cpu"), "cpu")
        assert not np.any(bank["sources"][q["match"].numpy()] == "0")
        q["projection"] = q["visual"]
        paths = net(*batch(q, bank, None, slice(None), "real"))[0].detach().numpy()
        anchors = q["start"].numpy()[None]
        p, g = reliability(anchors[:, :, None] + paths[None], anchors)
        return p[:, -32:], g[:, -32:]

    a, g1 = get()
    rows[0]["xy"][44:] += 100
    b, g2 = get()
    np.testing.assert_allclose(g1[:, :13], g2[:, :13])
    for k in (1, 4, 32):
        # The block beginning at 44 can depend on point 43, never point 44.
        n = min(32, 12 + k)
        np.testing.assert_allclose(roll(a, k)[:, :n], roll(b, k)[:, :n])
    with pytest.raises(ValueError):
        roll(a, 5)


def test_controls_and_single_demonstration_detail():
    idx = np.arange(64)
    perm = permutation(len(idx), 42, "cpu").numpy()
    assert np.all(perm != idx)
    np.testing.assert_equal(perm // len(CUTS), idx // len(CUTS))
    np.testing.assert_equal(np.sort(perm), idx)
    obs = np.arange(64).reshape(32, 2)
    exemplar = np.random.default_rng(2).normal(size=(48, 2))
    detail = texture(obs, np.ones(2), exemplar, np.ones(2))
    np.testing.assert_allclose(detail[-1], 0, atol=1e-8)
    assert np.any(abs(detail) > 0)
    np.testing.assert_allclose(texture(obs * 0, np.ones(2), exemplar, np.ones(2)), 0)
    with pytest.raises(ValueError):
        texture(obs[1:], np.ones(2), exemplar, np.ones(2))


def test_long_context_never_selects_by_query_future():
    from nexarm_fastrua.weld_rua.learning.episode_trend import progress

    rows, visual, hmm = group(28)
    train = rows[:26]
    query = rows[26:]
    a, _, first = progress(train, query, visual, hmm)
    for row in query:
        row["xy"] = row["xy"][:32]
        row["times"] = row["times"][:32]
    b, _, second = progress(train, query, visual, hmm)
    np.testing.assert_allclose(a, b)
    assert first == second
    with pytest.raises(ValueError):
        progress(train, train[:1], visual, hmm)
