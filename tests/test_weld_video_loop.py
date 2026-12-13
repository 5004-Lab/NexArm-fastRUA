"""Invariants of the real motion / evidence graph / trajectory prediction path."""

from types import SimpleNamespace
import numpy as np
import pytest

from nexarm_fastrua.weld_rua.experience.video_graph import coordinates, graph, segment
from nexarm_fastrua.weld_rua.files import digest, save
from nexarm_fastrua.weld_rua.studio.video_runs import frame, get


def fixture():
    rows = [
        dict(
            id=f"{v}-001",
            video=v,
            index=0,
            start=0,
            end=3,
            label="straight",
            split=split,
            reason="",
            features={},
            trace=[]
            if split == "excluded"
            else [[0, 0, 0], [1, 10, 0], [2, 10, 8], [3, 10, 16]],
        )
        for v, split in zip("abcd", ("train", "validation", "review", "excluded"))
    ]
    return dict(
        version="v",
        motion_version="m",
        rows=rows,
        counts={},
        classes=["straight", "zigzag", "crescent", "triangle"],
        labels={"straight": "直线形"},
        sources=[
            dict(
                id=v,
                number=v,
                sha256=v,
                document=[
                    dict(start=1, end=2, text="立焊"),
                    dict(start=3, end=4, text="盖面"),
                ],
            )
            for v in "abcd"
        ],
    )


def test_every_window_is_in_graph_but_only_training_changes_prior():
    data = fixture()
    base = graph(data)
    assert len(base["rows"]) == 4 and base["prior"]["ids"] == ["a-001"]
    assert base["prior"]["links"][0]["count"] == 1
    assert base["prior"]["links"][0]["sources"] == 1
    assert base["rules"][0]["context"] == "立焊" and len(base["rules"]) == 1
    ids = {v["id"] for v in base["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in base["edges"])
    assert base["rows"][-1]["parts"] == []
    data["sources"][1]["document"][0]["text"] = "平焊"
    data["rows"][1]["trace"] = [[0, 1, 0], [1, 1, 1], [3, 1, 1]]
    edited = graph(data)
    assert base["prior"] == edited["prior"] and edited["rows"] != base["rows"]


def test_suffix_cannot_rotate_or_rescale_input():
    raw = np.array([[i, i * 2, i * i] for i in range(10)], float)
    a = coordinates(raw)
    raw[5:, 1:] *= -100
    b = coordinates(raw)
    assert a["points"][:32] == b["points"][:32]
    assert a["points"][32:] != b["points"][32:]
    assert a["axis"] == b["axis"] and a["scale"] == b["scale"]
    assert len(a["points"]) == 64 and a["times"][31] < a["times"][32]
    with pytest.raises(ValueError):
        segment([[0, 0, 0], [0, 1, 1]])


def test_only_current_prior_and_manifest_frames_are_servable(tmp_path):
    rec = SimpleNamespace(work=tmp_path)
    folder = tmp_path / "video-runs" / "WLD-VIDEO-1"
    save(folder.parent / "latest.json", dict(id=folder.name))
    save(
        folder / "progress.json",
        dict(id=folder.name, version="v1", status="complete", prior_sha256="abc"),
    )
    save(folder / "predictions.json", dict(version="v1", prior="wrong"))
    with pytest.raises(ValueError):
        get(rec, part="predictions")
    with pytest.raises(ValueError):
        get(rec, part="../tracks")
    path = folder / "frames" / "a.jpg"
    path.parent.mkdir()
    path.write_bytes(b"frame")
    save(folder / "tracks.json", [dict(id="a", frame_sha256=digest(path))])
    assert frame(rec, folder.name, "a") == path
    path.write_bytes(b"changed")
    with pytest.raises(FileNotFoundError):
        frame(rec, folder.name, "a")


def test_graph_retrieval_backpropagates_through_spline_decoder():
    torch = pytest.importorskip("torch")
    from nexarm_fastrua.weld_rua.learning.video_fit import Policy, objective

    torch.manual_seed(41)
    head = Policy(graph(fixture())["prior"])
    x = torch.rand(32, 2)
    w, h = head.retrieve(x, head.encode())
    y, _, c = head(x, h)
    assert torch.allclose(w.sum(), torch.tensor(1.0))
    assert y.shape == (32, 2) and c.shape == (12, 2) and not c[0].any()
    objective(y, x).backward()
    assert head.states.grad.norm() > 0 and head.next.weight.grad.norm() > 0


def test_archived_metrics_keep_loss_and_direct_displacements(tmp_path):
    rec = SimpleNamespace(work=tmp_path)
    folder = tmp_path / "video-runs" / "WLD-VIDEO-2"
    save(folder.parent / "latest.json", dict(id=folder.name))
    scores = dict(ade=0.25, fde=0.42)
    recorded = dict(epoch=1, step=2, loss=0.35, model=scores)
    archived = dict(recorded, sensitivity=0.1)
    save(
        folder / "progress.json",
        dict(
            id=folder.name,
            status="complete",
            version="v2",
            prior_sha256="abc",
            history=[archived],
            best=archived,
        ),
    )
    save(
        folder / "predictions.json",
        dict(version="v2", prior="abc", rows=[dict(model=scores, sensitivity=0.1)]),
    )
    before = digest(folder / "progress.json")
    state = get(rec)
    assert state["best"] == recorded and state["history"] == [recorded]
    assert get(rec, part="predictions")["rows"] == [dict(model=scores)]
    assert digest(folder / "progress.json") == before


def test_paper_figure_uses_only_individual_source_series():
    from nexarm_fastrua.weld_research import aggregate

    rows = [
        dict(group=name, estimates=[dict(errors=[v, 2 * v])])
        for name, v in [("A", 1), ("B", 4), ("A", 3)]
    ]
    assert aggregate(rows) == dict(groups=["A", "B"], group_scores=[[[2, 4]], [[4, 8]]])
