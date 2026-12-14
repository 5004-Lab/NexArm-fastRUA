"""Evidence must fail closed for glare, occlusion, texture loss and wrong scenes."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from nexarm_fastrua.weld_rua.learning.tool_controls import compare
from nexarm_fastrua.weld_rua.learning.tool_evidence import report, summary, temporal
from nexarm_fastrua.weld_rua.learning.tool_grounding import KEYS, locate
from nexarm_fastrua.weld_rua.learning.tool_semantics import screen
from nexarm_fastrua.weld_rua.learning.tool_tracking import light, register


def test_arc_cannot_become_tip():
    a = np.zeros((288, 512), np.uint8)
    cv2.circle(a, (180, 150), 10, 255, -1)
    assert light(a) == pytest.approx([180, 150])
    assert not locate(np.repeat(a[:, :, None], 3, axis=2)).get("tip")
    cv2.circle(a, (300, 150), 10, 255, -1)
    assert light(a) is None


def test_motion_of_camera_is_not_a_stroke():
    cv2.setRNGSeed(13)
    a = np.random.default_rng(42).integers(0, 255, (280, 360), dtype=np.uint8)
    data = []
    for dx in (0, 4):
        data.append(
            {
                "tip": np.array([145.0 + dx, 150.0]),
                "shaft": np.array([60.0 + dx, 150.0]),
                "patch": np.array([190.0 + dx, 130.0]),
            }
        )
    register([a, np.roll(a, 4, axis=1)], data)
    assert data[1]["local"] == pytest.approx(data[0]["tip"], abs=0.12)
    bad = [
        {k: v for k, v in row.items() if k in ("tip", "shaft", "patch")} for row in data
    ]
    register([a, np.zeros_like(a)], bad)
    assert "local" not in bad[1]


def test_no_frequency_fabricated_no_gap_bridged():
    data = [{"gap": 1.0, "ref": 0, "local": [float(i * 3), 5.0]} for i in range(24)]
    data[13] = {}
    runs = temporal(data, np.arange(24) * 0.125)
    assert len(runs) == 1 and runs[0]["hi"] == 12
    assert runs[0]["rate"] is None and runs[0]["turns"] == 0
    assert "speed" not in data[-1] and "feed" not in data[13]


def test_motion_cycle_and_pause():
    t = np.arange(81) / 20
    data = [
        {"gap": 1.0, "ref": 0, "local": [x * 15, 7 * np.sin(2 * np.pi * x)]} for x in t
    ]
    r = temporal(data, t)[0]
    assert r["rate"] == pytest.approx(1.0, abs=0.06)
    assert r["amplitude"] == pytest.approx(7.0, abs=0.75)
    assert r["dwell"] == 0
    for i in range(31, 51):
        data[i]["local"] = data[30]["local"]
    assert temporal(data, t)[0]["dwell"] >= 1


def test_veto_keeps_diagnostics_only():
    f = {
        "tip": [1, 3],
        "local": [1, 2],
        "old": [4, 5],
        "prevErr": 2.0,
        "newErr": 0.1,
        "probe": [1, 3],
        "speed": 1.0,
    }
    row = {"frames": [f], "runs": [{}], "video": "v"}
    screen(row, [{"margin": x} for x in (2, -1, 0)])
    assert f["state"] == "veto" and f["rejected"] == [1, 3] and f["old"] == [4, 5]
    assert "speed" not in f and "probe" not in f
    assert row["runs"] == [] and summary([row])["tip"] == 0


def test_same_start_control_and_time_interpolation():
    frames = [{"time": i / 4, "seed": [i, 0], "tip": [i, 0]} for i in range(5)]
    frames[1].update(time=0.125, probe=[0.5, 0])
    row = {"frames": frames}

    def predict(i, t):
        assert i == 0 and t == [0, 0]
        return np.array([[0, 0]] * 5)

    compare(row, predict)
    assert frames[1]["linearErr"] == 0 and frames[1]["raftErr"] == 0.5
    assert not any("linearErr" in frames[i] for i in KEYS[:2])


def test_invalid_times_excluded():
    a = np.zeros((288, 512, 3), np.uint8)
    with pytest.raises(ValueError, match="timestamps"):
        report({"times": [0.0] * 64, "xy": [[0.0, 0.0]] * 64}, [a] * 64)
