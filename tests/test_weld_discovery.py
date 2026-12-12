"""Regression tests for temporal evidence, library updates and source isolation."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from nexarm_fastrua.weld_rua.studio import discovery, interpret
from nexarm_fastrua.weld_rua.studio.records import Records


def sample(path, times):
    # Neutral colour frames exercise the media pipeline, never a demonstration.
    av = pytest.importorskip("av")
    from fractions import Fraction

    with av.open(str(path), mode="w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=15)
        stream.width, stream.height = 160, 96
        stream.codec_context.time_base = stream.time_base = Fraction(1, 1000)
        for t in times:
            frame = av.VideoFrame.from_ndarray(
                np.full((96, 160, 3), 48, np.uint8), format="rgb24"
            )
            frame.pts = t
            frame.time_base = Fraction(1, 1000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))


def test_pts_and_new_library(tmp_path, monkeypatch):
    from nexarm_fastrua.weld_rua.studio.evidence import detection
    from nexarm_fastrua.weld_rua.studio.media import ingest

    rec = Records(root=tmp_path / "project", study=tmp_path, base=tmp_path / "missing")
    path = tmp_path / "arbitrary.mp4"
    sample(path, [0, 302, 815, 3580, 4000, 4280, 4600])
    row = ingest(rec, path, "../跨目录/焊接.mp4")
    assert not row["duplicate"]
    uid = row["id"]
    assert rec.clip(uid)["title"] == "焊接.mp4"
    assert ingest(rec, path, "副本.mov")["id"] == uid and len(rec.clips()) == 1
    frames = list(interpret.windows(rec.video(uid)))
    assert len(frames) == 2
    assert [p[0] for p in frames[1][2]] == pytest.approx([4, 4.28, 4.6], abs=0.001)
    assert detection(rec, uid, 3.59)["time"] == pytest.approx(3.58, abs=0.001)
    agent = SimpleNamespace(rec=rec, update=lambda **kw: None)
    for name in ("JOB-1", "JOB-2"):
        folder = rec.work / "jobs" / name
        folder.mkdir(parents=True)
        discovery.run(agent, folder)
    report = discovery.latest(rec)
    assert report["parent"] == "JOB-1" and report["counts"]["reused"] == 1
    assert (
        report["warning"]
        and not report["patterns"]
        and not report["clips"][0]["segments"]
    )
    assert report["changes"] == {
        "added": [],
        "removed": [],
        "changed": [],
        "edges_added": 0,
        "edges_removed": 0,
    }
    assert not report["stale"]
    # Both edits in the same clock tick must remain visible to training.
    monkeypatch.setattr(
        "nexarm_fastrua.weld_rua.studio.records.time",
        SimpleNamespace(time_ns=lambda: 1740000000000000000),
    )
    for start in (0.0, 1.0):
        rec.note(
            {
                "id": uid,
                "start": start,
                "end": start + 1,
                "phase": "during",
                "condition": "测试",
                "primitive": "advance",
                "text": "测试记录",
                "reason": "测试",
                "reviewer": "AB",
                "reviewed": False,
            }
        )
    assert discovery.latest(rec)["stale"]
    folder = rec.work / "jobs" / "JOB-3"
    folder.mkdir()
    discovery.run(agent, folder)
    current = discovery.latest(rec)
    assert (
        len(current["changes"]["added"]) == 2 and current["changes"]["edges_added"] == 2
    )
    assert len(discovery.latest(rec, "JOB-2")["clips"][0]["notes"]) == 0


def test_temporal_link_is_not_an_expert_label():
    w = interpret.parse(
        json.dumps(
            {
                "human": "可见",
                "activity": "操作",
                "text": "左侧手部抬起",
                "reviewed": True,
            }
        )
    )
    with pytest.raises(ValueError):
        interpret.parse('{"human": "可见", "activity": "操作"}')
    assert "reviewed" not in w
    clip = {
        "id": "v",
        "sha256": "abc",
        "source_id": "s",
        "start": 35.5,
        "intervals": [
            {
                "start": 0,
                "end": 4,
                "measured": [
                    [0, 0, 0, 0, 0, 1, 2],
                    [1, 0, 0, 0, 0, 5, 4],
                    [4, 0, 0, 0, 0, 900, 800],
                ],
            }
        ],
        "segments": [
            {"id": "a", "run": 0, "start": 1, "end": 4},
            {"id": "b", "run": 0, "start": 4, "end": 5},
        ],
    }
    result = {
        "model": "test",
        "version": "v",
        "windows": [dict(w, start=0, end=4), dict(w, start=4, end=6, human="不可见")],
    }
    discovery.align(clip, result, None)
    assert clip["windows"][1]["source_start"] == 39.5
    assert clip["windows"][0]["measurements"][0]["du_px"] == 4
    assert clip["segments"][0]["eligible"] and not clip["segments"][1]["eligible"]
    assert clip["segments"][1]["windows"] == ["v-V1"]
    graph = discovery.graph([clip], [])
    assert ["v-V1", "时间重叠", "b"] in graph["edges"]
    assert ["v-V0", "时间重叠", "b"] not in graph["edges"]
    assert not any(n["kind"] == "note" for n in graph["nodes"])


def test_repeat_evidence_uses_independent_sources():
    rows = [
        {
            "id": str(i),
            "clip": k,
            "features": {"advance": 1, "lateral": 0.05, "slow": 0.1},
        }
        for i, k in enumerate("abc")
    ]
    assert discovery.classify(rows, dict.fromkeys("abc", "one")) == []
    result = discovery.classify(rows, {"a": "one", "b": "one", "c": "two"})
    assert result[0]["sources"] == 2 and result[0]["clips"] == 3
    assert (
        discovery.classify(rows[::-1], {"a": "one", "b": "one", "c": "two"})[0]["id"]
        == result[0]["id"]
    )
    with pytest.raises(ValueError):
        discovery.segment(np.arange(30), np.zeros((30, 2)), 1)


def test_video_upload_api_isolated(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from nexarm_fastrua.weld_rua.studio.api import create_app

    monkeypatch.setenv("WELD_RUA_BASE", str(tmp_path / "none"))
    app = create_app(live_root=tmp_path / "empty", clients=["testclient"])
    base = "http://127.0.0.1:13006"
    prefix = "/fastrua/rl/research/live/"
    with TestClient(app, base_url=base) as client:
        key = client.get(prefix + "overview").json()["key"]
        assert client.get(prefix + "discovery").json() is None
        assert client.post(prefix + "upload?name=a", content=b"bad").status_code == 403
        client.headers.update({"Origin": base, "X-Weld-Key": key})
        assert client.post(prefix + "upload?name=a", content=b"bad").status_code == 422
        assert client.post(prefix + "job", json={"job": "pilot"}).status_code == 422
        for i in (1, 2):
            path = tmp_path / f"{i}.mp4"
            sample(path, [0, 500, 1000, 1000 + 200 * i])
            resp = client.post(
                prefix + "upload?name=" + path.name, content=path.read_bytes()
            )
            assert resp.status_code == 200 and not resp.json()["duplicate"]
        assert client.post(prefix + "job", json={"job": "discover"}).status_code == 202
        app.state.resources.studio.jobs.thread.join(12)
        result = client.get(prefix + "discovery").json()
        assert result["counts"]["candidates"] == 2
        assert not result["patterns"]


def test_teaching_source_is_read_only_and_opt_in(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from nexarm_fastrua.weld_rua.files import digest, save
    from nexarm_fastrua.weld_rua.studio.api import create_app
    from nexarm_fastrua.weld_rua.studio.teaching import build

    root = tmp_path / "study"
    library = tmp_path / "焊接教学"
    folder = library / "教学" / "第一课"
    folder.mkdir(parents=True)
    first = folder / "2 手法.mp4"
    sample(first, [0, 200, 400, 650, 980])
    (folder / "索引.m3u8").write_text("2 手法.mp4", encoding="utf8")
    second = folder / "10 讲解.MP4"
    app = create_app(live_root=root, clients=["testclient"])
    rec = app.state.resources.studio.rec
    assert not rec.clips()
    assert build(rec.work, library)["videos"] == 1
    uid = next(iter(rec.clips()))
    assert rec.video(uid) == first.resolve()
    assert not discovery.candidates(rec)
    sample(second, [0, 200, 700, 1400])
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {
            "path": p.relative_to(library).as_posix(),
            "sha256": digest(p),
            "size": p.stat().st_size,
        }
        for p in folder.iterdir()
    ]
    save(manifest, rows, lines=True)
    assert build(rec.work, library, manifest)["files"] == 3
    api = "/fastrua/rl/research/live/"
    with TestClient(app, base_url="http://127.0.0.1:13006") as client:
        clips = client.get(api + "overview").json()["clips"]
        assert client.get(api + "jobs").json()["teaching_count"] == 2
        assert client.get(api + "teaching").json() == clips
        assert [r["title"] for r in clips] == ["2 手法", "10 讲解"]
        assert clips[0]["id"] == uid and clips[0]["folder"] == "教学/第一课"
        assert clips[0]["dataset"] == "teaching"
        resp = client.get(
            api + "video", params={"id": uid}, headers={"Range": "bytes=3-17"}
        )
        assert resp.status_code == 206 and resp.content == first.read_bytes()[3:18]
        assert (
            client.get(api + "video", params={"id": "../manifest.jsonl"}).status_code
            >= 400
        )
    save(rec.work / "regions" / (uid + ".json"), {"roi": None})
    chosen = discovery.prepare(rec, discovery.candidates(rec))
    assert len(chosen) == 1 and rec.video(uid, chosen[0]) == first.resolve()
    assert chosen[0]["split"] == "archive"
    first.write_bytes(b"changed")
    with pytest.raises(ValueError):
        build(rec.work, library, manifest)
    assert len(rec.clips()) == 2
    with pytest.raises(ValueError):
        rec.video(uid)
