"""Stage supervision, graph ablation and elapsed-time weighting."""

import numpy as np
import pytest

from nexarm_fastrua.weld_rua.learning.stage_memory import StageMemory, stages, trace
from nexarm_fastrua.weld_rua.learning.stage_report import timing
from nexarm_fastrua.weld_rua.learning.state_retrieval import physical


def test_low_speed_overrides_turns_and_includes_forecast_boundary():
    delta = np.array([[1, 0], [-1, 0], [0, 0], [0.02, 0.03], [0.03, 0.04]])
    assert stages(delta, 0.049, [-1, 0]).tolist() == [1, 1, 2, 2, 0]


def test_stage_trace_matches_independently_scored_dwell():
    rng = np.random.default_rng(13)
    t = np.r_[0, np.cumsum(rng.uniform(0.04, 0.12, size=63))]
    xy = rng.normal(size=(64, 2)).cumsum(0) / 50
    xy[32:38] = xy[31]
    row = {
        "times": t,
        "xy": xy,
        "width": 1280,
        "height": 720,
        "code": "q",
        "sha256": "q",
    }
    state, speed = trace(row, xy[32:])
    slow = physical(row, xy[32:])["slow"]
    np.testing.assert_array_equal(state == 2, slow)
    assert np.all(speed[:6] == 0)
    assert (state == 2).sum() >= 6


def test_transition_prior_follows_the_retrieved_target_and_ablates_cleanly():
    bank = StageMemory.__new__(StageMemory)
    a = np.eye(4)
    b = a[[1, 0, 2, 3]]
    bank.stages = {"a": (a, np.zeros((32, 8))), "b": (b, np.ones((32, 8)))}
    bank.no_state = False
    paths = [
        {"path": "b", "key": "a", "weight": 0.6},
        {"path": "a", "key": "b", "weight": 0.4},
    ]
    x = bank.forecast(a[0], paths)
    np.testing.assert_allclose(x[0, :4], [0.4, 0.6, 0, 0])
    np.testing.assert_allclose(x[1, :4], a[0])
    np.testing.assert_allclose(x[:, 4:], 0.6)
    assert not bank.forecast(a[0], []).any()
    bank.no_state = True
    assert not bank.forecast(a[0], paths).any()


def test_confusion_uses_elapsed_seconds_not_frame_count():
    ref = {"times": [0] * 31 + [0, 1, 3, 4], "state": [2, 1, 0]}
    c = timing(ref, [0, 1, 0])
    assert c[2][0] == 0.25 and c[1][1] == 0.5 and c[0][0] == 0.25


def test_duration_allocation_has_stable_ties_and_gradients():
    torch = pytest.importorskip("torch")
    from nexarm_fastrua.weld_rua.learning.stage_policy import allocate

    scores = torch.tensor(
        [[0.0, 1.0, 1.0, 0.0], [2.0, 1.0, 0.0, 1.0]], requires_grad=True
    )
    time = allocate(scores, torch.tensor([0.25, 0.5]))
    assert time.tolist() == [[0, 1, 0, 0], [1, 1, 0, 0]]
    time.sum().backward()
    assert torch.isfinite(scores.grad).all()


def test_calibration_refuses_held_out_rows():
    pytest.importorskip("torch")
    from nexarm_fastrua.weld_rua.learning.stage_calibration import class_prior

    with pytest.raises(ValueError, match="training originals"):
        class_prior([{"split": "validation"}])
