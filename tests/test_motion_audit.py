"""Reproducibility checks for the motion benchmark and optical audit."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nexarm_fastrua.weld_rua.learning.audit_memory import detail, memory
from nexarm_fastrua.weld_rua.learning.motion_bench import (
    DecomposedLinear,
    PatchEncoder,
    forecast,
    kalman,
    windows,
)
from nexarm_fastrua.weld_rua.learning.motion_report import diagnose


@pytest.mark.parametrize("h", [4, 32])
def test_fixed_forecast_boundary_and_residual(h):
    rng = np.random.default_rng(137)
    x = rng.normal(size=(3, 64, 2))
    hist, target = windows(x, h)
    np.testing.assert_array_equal(target.reshape(-1, 32, 2), x[:, 32:])
    np.testing.assert_array_equal(hist[0], x[0, :32])
    wh = np.tile([0.8, 0.6], (3, 1))
    future = rng.normal(size=(3, 32, 2))
    plans = np.zeros((3, 8), int)
    plans[:, 1] = 2
    residual = detail(memory(x, wh, h), future, wh, plans)
    np.testing.assert_allclose(residual[:, 3::4], 0, atol=1.0e-9)
    np.testing.assert_allclose(residual[:, 4:8], 0)
    assert np.max(abs(residual)) > 0
    for cut in range(32, 64, h):
        y = x.copy()
        y[:, cut:] = 999.0
        stop = cut + h - 32
        a = detail(memory(y, wh, h), future, wh, plans)
        np.testing.assert_allclose(residual[:, :stop], a[:, :stop])


@pytest.mark.parametrize("h", [4, 32])
def test_baseline_batch_order(h):
    x = np.full((2, 32, 2), 0.27)
    np.testing.assert_allclose(kalman(x, h, 0.3), np.full((2, h, 2), 0.27))
    a = torch.randn(3, 32, 2)
    for net in (PatchEncoder(h), DecomposedLinear(h)):
        net.eval()
        y = forecast(net, a)
        assert y.shape == (3, h, 2)
        torch.testing.assert_close(y[:1], forecast(net, a[:1]))


def test_audit_does_not_drop_high_error_frames():
    refs = [{"code": "a", "xy": np.zeros((64, 2)), "width": 512, "height": 288}]
    logs = [{"code": "a", "size": [512, 288], "back": [0] * 32 + [1, 2, 5, 10] * 8}]
    p = {"adaptive": np.ones((1, 32, 2))}
    scores = diagnose(logs, refs, p)
    assert [v["count"] for v in scores] == [8] * 4
    assert scores[-1]["adaptive"] == pytest.approx(np.sqrt(2))
