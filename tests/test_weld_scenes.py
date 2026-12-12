"""Timestamp, provenance and failure-isolation tests requiring no model downloads."""

from types import SimpleNamespace

import pytest

from nexarm_fastrua.weld_rua.files import save
from nexarm_fastrua.weld_rua.studio import discovery, scenes
from nexarm_fastrua.weld_rua.studio.perception import interpret_shot, parse_scene


def test_text_cannot_confirm_a_human_action():
    result = parse_scene(
        '{"scene":"图文教学","activity":"操作","human":"可见","text":"图上有文字"}'
    )
    assert result["activity"] == "不确定"
    assert parse_scene('{"text":"画面过曝"}')["human"] == "不确定"
    with pytest.raises(ValueError):
        parse_scene('{"human":"可见","activity":"操作"}')

    class Broken:
        def describe(self, *args, **kwargs):
            raise ValueError

    result = interpret_shot(Broken(), 0, 1, [(0, 0, None), (0.5, 1, None)], [])
    assert result.get("error") and not result.get("text")


def test_scene_time_join_does_not_modify_source_or_annotation(tmp_path):
    sha = "1" * 64
    row = {"id": "sample", "kind": "archive_rgb", "sha256": sha, "start": 5}
    rec = SimpleNamespace(work=tmp_path, clips=lambda: {"sample": row})
    base = {"sha256": sha, "version": scenes.VERSION, "complete": True}

    def store(role, **data):
        save(scenes.result_path(tmp_path, role, sha), {**base, **data})

    store(
        "audio",
        transcript=[
            {"start": 0, "end": 2, "text": "视频讲解"},
            {"start": 2, "end": 4, "text": "讲解二"},
        ],
    )
    store(
        "subtitles",
        captions=[{"start": 1, "end": 2, "text": "原片字幕", "score": 0.99}],
    )
    store(
        "video",
        windows=[
            {
                "start": i,
                "end": i + 2,
                "text": "观察",
                "human": "不可见",
                "activity": "展示",
                "samples": [i, i + 1],
            }
            for i in (0, 2)
        ],
    )
    data = scenes.report(rec, "sample")
    a, b = data["windows"]
    assert a["instruction_source"] == "ocr" and a["instruction_text"] == "原片字幕"
    assert b["instruction_source"] == "asr" and b["instruction_text"] == "讲解二"
    assert a["source_start"] == 5 and b["source_end"] == 9
    assert a["utterances"] == [0] and b["captions"] == []
    stored, err = discovery._model(SimpleNamespace(rec=rec), tmp_path, [row])
    assert stored["sample"] == data and err is None
    assert not (tmp_path / "notes").exists()
    assert "instruction_text" not in scenes.lookup(tmp_path, "video", sha)["windows"][0]
    row["sha256"] = "2" * 64
    assert not scenes.report(rec, "sample")["windows"]


def test_ocr_consensus_keeps_distinct_numbers():
    lines = [
        {"text": text, "start": i * 0.5, "score": 0.97}
        for i, text in enumerate(
            ["观察材料表面", "观察材科表面", "位置距离为1毫米", "位置距离为2毫米"]
        )
    ]
    assert (
        scenes.caption_excerpt(lines, "观察材料表面，位置距离为2毫米")
        == "观察材料表面，位置距离为1毫米，位置距离为2毫米"
    )
