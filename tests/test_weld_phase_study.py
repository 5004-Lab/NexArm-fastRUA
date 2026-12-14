"""Controls for harmonic fitting at the forecast boundary."""

import numpy as np
import pytest

from nexarm_fastrua.weld_rua.learning.phase_memory import Wave, align, fit_wave
from nexarm_fastrua.weld_rua.learning.teaching_report import paired


def test_rotated_wave_continuation_and_control():
    t = np.linspace(-4, 0, 32)
    phase = 2.8
    q = fit_wave(t, 0.7 * np.cos(np.pi * t + phase) + 2 - 0.8 * t)
    assert q.hz == pytest.approx(0.5)
    assert q.amplitude == pytest.approx(0.7)
    t = np.linspace(0, 4, 33)
    donor = fit_wave(t, 0.7 * np.cos(1.5 * np.pi * t - 2.9) + t)
    y, shift, w = align(q, donor, t)
    raw, _, w0 = align(q, donor, t, False)
    assert w == w0 and 0 < w < 1
    assert -np.pi <= shift <= np.pi
    assert raw[0] == pytest.approx(0) and y[0] == pytest.approx(0)
    np.testing.assert_allclose(
        y, 0.7 * w * (np.cos(np.pi * t + phase) - np.cos(phase)), atol=1e-10
    )
    assert np.linalg.norm(y - raw) > 0.1


def test_opposite_donors_reinforce_only_after_rotation():
    q = Wave(0.6, 0.1, 0.6, 1)
    t = np.linspace(0, 4, 33)
    donors = [Wave(0.6, a, 0.6, 1) for a in (0, np.pi)]

    def mixture(enabled):
        return np.mean([align(q, d, t, enabled)[0] for d in donors], axis=0)

    assert np.ptp(mixture(True)) > 1.15
    assert np.ptp(mixture(False)) < 1e-9


def test_flat_is_not_a_periodic_motion():
    t = np.linspace(-3, 0, 32)
    flat = fit_wave(t, 0.4 * t)
    for a, b in [(flat, Wave(0.7, 1, 0.6, 0.8)), (Wave(0.7, 1, 0.5, 0.9), flat)]:
        wave, _, w = align(a, b, t)
        assert not wave.any() and w == 0
    with pytest.raises(ValueError):
        fit_wave(t[::-1], t)


def test_rotation_comparison_uses_equal_source_weights():
    refs = [{"source": s} for s in "aaab"]
    runs = [
        {"arm": a, "rows": [{"metrics": {"ade": v}} for v in values]}
        for a, values in [("real", [1, 1, 1, 5]), ("noRotation", [2, 2, 2, 4])]
    ]
    gain = paired(runs, refs, ("noRotation",))["ade"]["noRotation"]
    assert gain["n"] == 2 and gain["delta"] == 0 and gain["wins"] == 1
