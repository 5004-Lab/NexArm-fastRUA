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


@pytest.mark.parametrize("period,angle,reverse",[(1.2,.3,True),(2.,1.5,False),(2.5,2.7,True)])
def test_closed_triangles_without_speech(period,angle,reverse):
    t=np.arange(0,10,1/15)
    phase=t%period/period
    corners=np.array([[0,-21],[23,15],[-19,12],[0,-21]])
    xy=np.stack([np.interp(phase,[0,.33,.67,1],x) for x in corners.T],axis=1)
    if reverse:
        xy=xy[::-1]
    rotate=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    pts=np.column_stack([t,(xy+np.column_stack([t*3,0*t]))@rotate+[170,140]])
    (part,)=technique.analyze((640,360),pts,{})
    assert part["label"]==part["evidence"]["shape"]=="triangle"
    tri=part["evidence"]["triangle"]
    assert len(set(tri["corners"]))==3
    assert tri["period"]==pytest.approx(period,abs=.1)
    assert part["features"]["frequency"]==pytest.approx(1/period,abs=.03)
    assert part["features"]["advance"]==pytest.approx(3,abs=.5)
    encode(part)


def test_circles_and_spoken_triangle_are_not_triangular_paths():
    t=np.arange(0,10,1/15)
    circle=np.column_stack([t,25*np.cos(t*3)+t,25*np.sin(t*3)])
    cue={"captions":[{"text":"三角运条手法","start":2,"end":4}]}
    assert technique.text_cues(cue)[0]["label"]=="triangle"
    assert not technique.text_cues({"captions":[{"text":"不要用三角形运条","start":0,"end":1}]})
    for path in (circle,observations(),observations("crescent"),observations("straight")):
        part=technique.analyze((640,360),path,cue)[0]
        assert part["label"]=="unknown"
        assert "triangle" not in part["evidence"]


def test_local_advance_retains_measured_interval_and_rejects_static_noise():
    from nexarm_fastrua.weld_rua.studio.motion_shapes import local_advance

    t=np.arange(0,8,1/15)
    points=np.column_stack([t*6,0*t])
    points[t<1.4,1]=20
    points[t>7,1]=25
    _, span=local_advance(t,points,.5)
    assert .59<=span["fraction"]<1
    assert span["start"]>0 and span["end"]<t[-1]
    assert local_advance(t,np.ones_like(points),.5) is None


def test_multiframe_registration_rejects_an_inconsistent_match():
    from nexarm_fastrua.weld_rua.studio.motion_track import solve_camera_path

    path=np.arange(30)[:,None]*np.array([1.,-.5])
    edges=[(i,i-lag,*(path[i]-path[i-lag])) for lag in (1,3,6) for i in range(lag,len(path))]
    edges[11]=(12,11,17.,-12.)
    np.testing.assert_allclose(solve_camera_path(len(path),edges),path,atol=.25)
