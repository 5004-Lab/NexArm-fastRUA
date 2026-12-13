"""Geometric invariants and refusal cases. No test data is published as evidence."""

from types import SimpleNamespace

import numpy as np
import pytest

from nexarm_fastrua.weld_rua.files import encode
from nexarm_fastrua.weld_rua.studio import technique


def observations(style="zigzag"):
    t = np.arange(0, 10, 1 / 15)
    y = np.arcsin(np.sin(2 * np.pi * 0.7 * t)) * 2 / np.pi
    x = 6 * t + (8 * (1 - y**2) if style == "crescent" else 0)
    return np.column_stack(
        (t, 125 + x, 190 + (0 * y if style == "straight" else 13 * y))
    )


@pytest.mark.parametrize("name", ["straight", "zigzag", "crescent"])
def test_recognition_uses_the_path_and_real_timestamps(name):
    samples = observations(name)
    samples[:, 1:] = samples[:, 1:] @ np.array([[0.0, 1.0], [-1.0, 0.0]]) + [400, 0]
    (result,) = technique.analyze([640, 360], samples, {})
    assert result["label"] == name
    assert result["features"]["advance"] == pytest.approx(6, abs=0.2)
    assert result["features"]["dwell"] == 0
    if name == "straight":
        assert result["features"]["frequency"] is None
        assert result["features"]["amplitude"] is None
    else:
        assert result["features"]["frequency"] == pytest.approx(0.7, abs=0.04)
        assert result["features"]["amplitude"] > 9
    encode(result)


def test_gaps_and_dwell():
    samples = observations("straight")
    samples[:, 1] = (
        125 + 6 * np.minimum(samples[:, 0], 3) + 6 * np.maximum(samples[:, 0] - 4, 0)
    )
    (result,) = technique.analyze([640, 360], samples, {})
    assert 0.6 < result["features"]["dwell"] < 1.1
    assert len(result["stops"]) == 1
    first, second = technique.analyze(
        [640, 360], np.delete(samples, np.s_[70:85], 0), {}
    )
    assert first["end"] + 1 < second["start"]


def test_reject_conflicting_or_unrelated_evidence():
    samples = observations()

    def event(text):
        return {"text": text, "start": 2.0, "end": 5.0}

    assert not technique.text_cues({"captions": [event("不建议采用锯齿")]})
    assert not technique.text_cues({"captions": [event("锯齿或者反月牙")]})
    for scene in [
        {"captions": [event("采用三角形运条")]},
        {"transcript": [event("反月牙")]},
        {"windows": [{**event("展示模型"), "activity": "展示"}]},
    ]:
        (result,) = technique.analyze([640, 360], samples, scene)
        assert result["label"] == "unknown"
    assert technique.analyze([640, 360], np.empty((0, 6)), {}) == []
    assert technique.arc_center(np.zeros((160, 240, 3), dtype=np.uint8)) is None


def test_registered_output_is_bound_to_the_original_video(tmp_path, monkeypatch):
    from nexarm_fastrua.weld_rua.studio import scenes

    row = {"title": "反月牙", "sha256": "abc", "start": 0, "end": 10}
    rec = SimpleNamespace(
        work=tmp_path,
        study=tmp_path,
        clips=lambda: {"VID": row},
        video=lambda *_: tmp_path,
    )
    monkeypatch.setattr(technique, "scan", lambda *_: ([640, 360], observations()))
    monkeypatch.setattr(scenes, "report", lambda *_: {})
    technique.run(rec, "VID")
    item = technique.report(rec, "VID")
    assert item["segments"][0]["label"] == "zigzag"
    assert item["timebase"] == "video_pts_seconds"
    assert "trace" not in technique.report(rec)["clips"][0]["segments"][0]
    row["sha256"] = "changed"
    assert technique.report(rec, "VID") is None
    assert technique.report(rec)["clips"] == []
