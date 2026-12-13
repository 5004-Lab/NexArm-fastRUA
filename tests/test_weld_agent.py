from types import SimpleNamespace
import pytest

from nexarm_fastrua.weld_rua.studio.agent_runs import get
from nexarm_fastrua.weld_rua.files import save, digest
from nexarm_fastrua.weld_rua.experience.agent import plan_ok, review_ok, parse
from nexarm_fastrua.weld_rua.experience.semantic_graph import knowledge, align


def record(code, split="train"):
    return dict(
        code=code,
        split=split,
        decision=dict(label="月牙形"),
        quote=None,
        concept=dict(scene="室内", move="摆动", intent="未知", basis="未知"),
    )


def test_no_tools_except_media_and_valid_indices():
    valid = dict(tool="sequence", a=1, b=7, x=320, y=630, first="其他")
    assert plan_ok(valid)
    for override in [dict(tool="python"), dict(b=8), dict(y=-1), dict(a=7)]:
        assert not plan_ok({**valid, **override})
    assert not review_ok({"label": "类别"})
    assert parse('text {"first":"直线形"}') == {"first": "直线形"}


def test_graph_source_links_and_vocabulary_partitions():
    g = knowledge([record("a"), record("b"), record("c", "validation")])
    assert len(g["edges"]) == 15
    assert sorted(n["codes"] for n in g["nodes"] if n["kind"] == "动作") == [
        ["a", "b"],
        ["c"],
    ]
    for e in g["edges"]:
        for k in ("source", "target"):
            assert e["code"] in next(n["codes"] for n in g["nodes"] if n["id"] == e[k])


def test_lexicon_never_imports_validation_and_resume_is_stable(tmp_path):
    rows = [record(str(i)) for i in range(5)] + [record("v", "validation")]
    calls = []

    def many(tasks, check, limit):
        calls.append(tasks[0][0])
        return [
            dict(scene="室内", move="测试专用动作", intent="未知", basis="未知", rationale="无")
            for _ in tasks
        ]

    engine = SimpleNamespace(many=many)
    align(engine, rows, tmp_path)
    align(engine, rows, tmp_path)
    assert len(calls) == 3
    assert "测试专用动作" in calls[1] and "测试专用动作" not in calls[2]


def test_path_projection_excludes_query_and_unseen_observations():
    pytest.importorskip("torch")
    from nexarm_fastrua.weld_rua.learning.graph_vla import serialize

    records = [record("a"), record("b")]
    records[0]["concept"]["move"] = "物理留出"
    assert serialize(knowledge(records), {"a"}) == "月牙形｜室内｜摆动｜未知"
    with pytest.raises(ValueError):
        serialize(knowledge([record("v", "validation")]))


def test_agent_run_epoch_and_control_identity(tmp_path):
    rec = SimpleNamespace(work=tmp_path)
    src = tmp_path / "agent-runs" / "WLD-AGENT-4"
    save(src / "graph.json", dict(id=src.name))
    path = tmp_path / "policy-runs" / "WLD-VLA-2"
    save(path.parent / "latest.json", dict(id=path.name))
    state = dict(
        id=path.name,
        corpus=src.name,
        graph=digest(src / "graph.json"),
        status="complete",
        epoch=2,
        epochs=2,
        seed=42,
        pid=4,
    )
    save(path / "state.json", dict(state, control=False))
    assert get(rec)["control"] is None
    save(path / "control/state.json", dict(state, control=True))
    data = dict(
        id=path.name,
        corpus=src.name,
        epoch=1,
        rows=[dict(code="a", model={}, pred=[[1, 1]])],
    )
    save(path / "predictions-1.json", data)
    save(path / "control/predictions-1.json", data)
    s = get(rec)
    assert "pid" not in s and "pid" not in s["control"]
    assert get(rec, part="predictions", epoch=1)["rows"][0]["independent"] == [[1, 1]]
    with pytest.raises(ValueError):
        get(rec, part="predictions", epoch=3)
    save(path / "control/predictions-1.json", dict(data, epoch=2))
    with pytest.raises(ValueError):
        get(rec, part="predictions", epoch=1)
    save(src / "graph.json", dict(id="mismatch"))
    with pytest.raises(ValueError):
        get(rec, part="graph")


def test_native_history_and_future_queries_are_differentiable():
    torch = pytest.importorskip("torch")
    from nexarm_fastrua.weld_rua.learning.graph_vla import ActionQueries

    h = ActionQueries(32)
    tokens = h.tokens(torch.rand(32, 2))
    assert tokens.shape == (64, 32)
    h.out(tokens).square().sum().backward()
    assert h.time[0].weight.grad.norm() > 0
    assert h.history[0].weight.grad.norm() > 0


def test_legacy_labels_and_tracks_are_never_accepted_as_agent_inputs():
    from nexarm_fastrua.weld_rua.experience.agent import cohort, point_ok

    src = dict(
        id="a", number=3, sha256="abc", captions=[], transcript=[], label="legacy"
    )
    row = dict(
        id="clip",
        video="a",
        index=1,
        start=2,
        end=4,
        split="train",
        xy=[[1, 2]],
        label="legacy",
    )
    d = cohort(dict(version="test", sources=[src], rows=[row]))
    assert d["rows"][0]["split"] == "train"
    assert "xy" not in d["rows"][0] and "label" not in d["rows"][0]
    assert "label" not in d["sources"][0]
    assert point_ok(dict(point_2d=[0, 1000]))
    for xy in [[-1, 2], [False, 3], [6], [1001, 92], ""]:
        assert not point_ok(dict(point_2d=xy))


def test_rebuild_invokes_agent_then_two_policies(monkeypatch, tmp_path):
    from nexarm_fastrua.weld_rua.studio import jobs, agent_runs

    js = jobs.Jobs(SimpleNamespace(work=tmp_path))
    js.active = {"id": "14"}
    monkeypatch.setattr(
        agent_runs, "get", lambda rec: dict(status="complete", control=None)
    )
    runs = []
    monkeypatch.setattr(jobs.subprocess, "run", lambda cmd, **opts: runs.append(cmd))
    uid = js.execute(
        dict(job="agent_train", corpus="WLD-AGENT-2", epochs=8, rebuild=True),
        "14",
        tmp_path,
    )
    assert len(runs) == 3 and uid == "WLD-VLA-14"
    assert runs[0][-2:] == ["WLD-AGENT-2", "WLD-AGENT-14"]
    assert runs[1][-4:] == ["WLD-AGENT-14", uid, "--epochs", "8"]
    assert runs[2] == runs[1] + ["--control"]


def test_blind_replay_without_any_full_trajectory(tmp_path):
    from nexarm_fastrua.weld_rua.studio.online import replay
    import base64

    frames = tmp_path / "frames"
    frames.mkdir()
    img = frames / "window.jpg"
    img.write_bytes(b"frame")
    save(
        tmp_path / "prefix.json",
        {"case": dict(id="window", xy=[[0, 0]] * 32, frame_sha256=digest(img))},
    )
    state = dict(prefix=digest(tmp_path / "prefix.json"))
    data = replay(tmp_path, tmp_path, state, "case")
    assert set(data) == {"xy", "jpeg"} and len(data["xy"]) == 32
    assert base64.b64decode(data["jpeg"]) == b"frame"
    img.write_bytes(b"modified")
    with pytest.raises(ValueError):
        replay(tmp_path, tmp_path, state, "case")


def test_motion_partition_independence_conservation_and_graph_features():
    import numpy as np
    from nexarm_fastrua.weld_rua.experience.kinematics import decompose, codebook

    rng = np.random.default_rng(4)
    rows = [
        dict(
            record(str(i), "train" if i < 3 else "validation"),
            times=list(range(64)),
            xy=rng.normal(size=(64, 2)),
            width=320,
            height=240,
        )
        for i in range(4)
    ]
    D = decompose(rows)
    rows[-1]["xy"] *= 72
    assert decompose(rows) == D
    for r in rows:
        m = r["motion"]
        assert sum(m["dwell"]) == pytest.approx(m["duration"])
        assert sum(m["travel"]) == pytest.approx(m["path"])
        np.testing.assert_allclose(np.array(m["posterior"]).sum(1), 1)
        assert np.sum(m["transitions"]) == pytest.approx(62)
    g = knowledge(rows[:3])
    assert len(g["edges"]) == 3 * 27
    v = codebook(g, {"1"})
    assert v.shape == (2, 24)
    np.testing.assert_allclose(v.reshape(2, 4, 6)[:, :, 0].sum(1), 1)
    with pytest.raises(ValueError):
        codebook(knowledge(rows))
