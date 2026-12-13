"""Dataset selection, input encoding and manuscript regressions."""

import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from nexarm_fastrua.weld_rua.studio import dataset


def test_full_document_preserves_sentences_and_falls_back_by_source():
    speech = {"start": 0, "end": 10, "text": "连续讲解"}
    frame = {"start": 0, "end": 8, "text": "画面"}
    caption = {"start": 11, "end": 12, "text": "补充字幕"}
    scene = {
        "transcript": [speech],
        "captions": [speech, caption, {**caption, "start": 12, "end": 13}],
        "windows": [frame],
    }
    assert dataset.document(scene) == [
        {**speech, "source": "语音"},
        {**caption, "source": "字幕", "end": 13},
    ]
    assert caption["end"] == 12
    assert dataset.document({"windows": [frame]}) == [{**frame, "source": "画面描述"}]
    assert dataset.document({}) == []


def test_motion_rows_are_usable_and_disjoint(tmp_path):
    segment = {
        "start": 0,
        "end": 3,
        "label": "straight",
        "trace": [[0, 1, 3], [1, 2, 5], [3, 4, 3]],
    }
    rows = [
        dataset.sample(segment, i, uid)
        for i, uid in enumerate(["source1", "source1", "source2"])
    ]
    rows.append(dataset.sample({**segment, "label": "triangle"}, 3, "source3"))
    rows.append(
        dataset.sample(
            {**segment, "evidence": {"scene_disagreement": True}}, 4, "source4"
        )
    )
    rows.append(
        dataset.sample({**segment, "trace": [[1, 2, 3], [1, 3, 4]]}, 5, "source4")
    )
    dataset.partition(rows)
    assert [r["split"] for r in rows] == [
        "train",
        "train",
        "validation",
        "train",
        "review",
        "excluded",
    ]
    path = dataset.archive(SimpleNamespace(work=tmp_path), "WLD-MOTION-" + "0" * 16)
    dataset.publish(path, {"rows": rows, "sources": []})
    with zipfile.ZipFile(path) as z:
        assert len(z.read("selection.jsonl").splitlines()) == 6
        train = [json.loads(line) for line in z.read("train.jsonl").splitlines()]
        val = json.loads(z.read("validation.jsonl"))
        assert len(train) == 3 and val["video"] not in {r["video"] for r in train}
        assert np.asarray(val["x"]).shape == (64, 2)
        assert val["x"][21] == pytest.approx([1 / 3, 2 / 3])
        assert dataset.CLASSES[val["y"]] == "straight"
    with pytest.raises(ValueError):
        dataset.archive(SimpleNamespace(work=tmp_path), "../malformed")
