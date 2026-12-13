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
    from nexarm_fastrua.weld_rua.studio import motion_track, scenes

    row = {"title": "反月牙", "sha256": "abc", "start": 0, "end": 10}
    rec = SimpleNamespace(
        work=tmp_path,
        study=tmp_path,
        clips=lambda: {"VID": row},
        video=lambda *_: tmp_path,
    )
    monkeypatch.setattr(technique, "scan", lambda *_: ([640, 360], observations()))
    monkeypatch.setattr(
        motion_track, "remeasure", lambda *_: [measured(observations())]
    )
    monkeypatch.setattr(scenes, "report", lambda *_: {})
    technique.run(rec, "VID")
    item = technique.report(rec, "VID")
    assert item["segments"][0]["label"] == "zigzag"
    assert item["timebase"] == "video_pts_seconds"
    assert "trace" not in technique.report(rec)["clips"][0]["segments"][0]
    row["sha256"] = "changed"
    assert technique.report(rec, "VID") is None
    assert technique.report(rec)["clips"] == []


def measured(points):
    quality = np.tile([0.0, 1.0, 0.15, 0.12, 250.0], (len(points), 1))
    return np.column_stack((points, points[:, 1:], quality))


def test_fixed_window_ignores_baseline_label_and_rejects_reflections():
    points = observations()
    windows = technique.analyze((640, 360), points, {})
    windows[0]["label"] = "crescent"
    samples = measured(points)
    (item,) = technique.refine((640, 360), windows, [samples], {})
    assert item["baseline"]["label"] == "crescent"
    assert item["label"] == "zigzag"
    assert item["start"] == windows[0]["start"] and item["end"] == windows[0]["end"]
    encode(item)
    samples[:, 6:8] = 0
    scene = {"captions": [{"text": "采用锯齿", "start": 2, "end": 5}]}
    (item,) = technique.refine((640, 360), windows, [samples], scene)
    assert item["label"] == "inactive" and not item["trace"]
    assert all(x is None for x in item["features"].values())


def test_no_swing_is_directional_evidence_only():
    text = {"captions": [{"text": "焊枪不需要摆动", "start": 0, "end": 2}]}
    assert technique.text_cues(text)[0]["label"] == "straight"
    assert technique.analyze((640, 360), observations(), text)[0]["label"] == "unknown"
    assert not technique.text_cues(
        {"captions": [{"text": "不建议走直线", "start": 0, "end": 2}]}
    )
    assert (
        technique.analyze((640, 360), observations("straight"), text)[0]["label"]
        == "straight"
    )


def test_slow_sweep_keeps_only_local_events():
    t = np.arange(0, 32, 1 / 15)
    y = np.sin(2 * np.pi * t / 5)
    points = measured(np.column_stack([t, 3 * t + 7 * (1 - y * y), 120 + 15 * y]))
    windows = technique.analyze((640, 360), points, {})
    data = np.array_split(points, 3)
    results = technique.refine(
        (640, 360),
        windows,
        data,
        {"captions": [{"text": "反月牙运条", "start": 0, "end": 1}]},
    )
    assert len(results) == 3
    for r in results:
        assert r["features"]["frequency"] == pytest.approx(0.2, abs=0.03)
        assert all(r["start"] <= a < b <= r["end"] + 0.0001 for a, b, *_ in r["cycles"])
    gap = points.copy()
    gap[70:, 0] += 1
    (part,) = technique.refine((640, 360), windows[:1], [gap], {})
    assert not part["trace"]


def test_localize_tracks_the_seed_not_a_distant_white_highlight():
    import cv2

    from nexarm_fastrua.weld_rua.studio.motion_track import localize

    img = np.zeros((200, 250, 3), np.uint8)
    cv2.circle(img, (60, 70), 15, (190, 180, 20), -1)
    cv2.circle(img, (60, 70), 6, (240, 240, 240), -1)
    cv2.circle(img, (130, 110), 20, (255, 255, 255), -1)
    center, spread, *_ = localize(img, (62, 72))
    np.testing.assert_allclose(center, [60, 70], atol=1)
    assert spread > 0.8
    assert localize(img, (190, 150)) is None
