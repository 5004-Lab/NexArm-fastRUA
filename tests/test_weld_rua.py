"""Offline regression checks. No training data, CUDA, network or arm required."""

from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nexarm_fastrua.weld_rua.experience.graph import (
    graph,
    measure,
    prior,
    tensors,
    validate_pairs,
)
from nexarm_fastrua.weld_rua.experience.motion import N, basis, relative_xy
from nexarm_fastrua.weld_rua.experience.pairs import synthetic
from nexarm_fastrua.weld_rua.files import digest, load_rows, save
from nexarm_fastrua.weld_rua.learning.policy import SplinePolicy
from nexarm_fastrua.weld_rua.studio.pilot import frame, report
from nexarm_fastrua.weld_rua.studio.records import Records
from nexarm_fastrua.weld_rua.transfer.ppo import rollout
from nexarm_fastrua.weld_rua.transfer.space import retarget


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    return synthetic(tmp_path_factory.mktemp("paired-demo"))


def test_training_and_transfer_routes_coexist_with_discovery(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from nexarm_fastrua.weld_rua.studio import api

    rec = Records(root=tmp_path, study=tmp_path.parent)
    save(rec.archive / "ledger.jsonl", [], lines=True)
    demo = {
        "id": "demo",
        "side": "A",
        "kind": "simulation",
        "geometry": "arc",
        "split": "test",
        "operator": "H",
    }
    data = rec.dataset / "demonstrations.jsonl"
    save(data, [demo], lines=True)
    model = rec.root / rec.config["model"]
    save(
        model / "all.jsonl",
        [dict(**demo, tokens=[], controls=[], language_state=[])],
        lines=True,
    )
    save(model / "result.json", {"data_sha256": digest(data)})
    save(model / "epochs.jsonl", [{"epoch": 1}], lines=True)
    save(rec.archive / "summary.json", {})
    save(rec.archive / "text.jsonl", [], lines=True)
    save(rec.collection / "plan.json", {})
    app = api.create_app(live_root=tmp_path, clients=["testclient"])
    monkeypatch.setattr(app.state.resources.studio.jobs, "start", lambda body: body)
    monkeypatch.setattr(
        api, "state_stream", lambda *_: iter([b'{"event":"complete"}\n'])
    )
    base = "http://127.0.0.1:13006"
    prefix = api.BASE + "/research/live/"
    with TestClient(app, base_url=base) as client:
        overview = client.get(prefix + "overview").json()
        assert overview["research"] and overview["samples"][0]["id"] == "demo"
        assert client.get(prefix + "discovery").json() is None
        assert client.get(prefix + "model").json()["history"]["trajectory"] == [
            {"epoch": 1}
        ]
        assert "runs" in client.get(prefix + "pilot").json()
        assert client.get(prefix + "replays").json() == []
        for name in (
            "SIM-1720000000000000010",
            "SIM-1720000000000000009",
            "SIM-pending",
        ):
            save(
                rec.work / "simulations" / (name + ".json"), {"initial": {"run": name}}
            )
        archived = client.get(prefix + "replays").json()
        assert archived == ["SIM-1720000000000000010", "SIM-1720000000000000009"]
        assert (
            client.get(prefix + "simulation", params={"id": archived[0]}).json()[
                "initial"
            ]["run"]
            == archived[0]
        )
        client.headers.update({"Origin": base, "X-Weld-Key": overview["key"]})
        for job in (
            {"job": "discover"},
            {"job": "pilot"},
            {"job": "train", "epochs": 2},
            {
                "job": "ppo",
                "model": model.name,
                "iterations": 10,
                "seed": 1,
                "feedback": "prior",
            },
        ):
            response = client.post(prefix + "job", json=job)
            assert response.status_code == 202 and response.json() == job
        params = {
            "id": "demo",
            "geometry": "arc",
            "length": 120,
            "model": model.name,
            "policy": overview["policy"],
        }
        assert (
            client.post(prefix + "execute", json=params).json()["event"] == "complete"
        )


def test_video_coordinates_are_relative():
    t = np.linspace(0, 4, 32)
    xy = np.column_stack([t, np.sin(t)])
    rotated = 10 * xy @ np.array([[0, 1], [-1, 0]]) + [21, 76]
    np.testing.assert_allclose(relative_xy(t, xy), relative_xy(t, rotated), atol=1e-12)
    with pytest.raises(ValueError):
        relative_xy(t, np.ones_like(xy))
    with pytest.raises(ValueError):
        relative_xy(np.zeros_like(t), xy)


def test_only_training_workers_provide_knowledge(records):
    pairs = validate_pairs(records)
    assert Counter(r["split"] for r, _ in pairs) == {"train": 36, "val": 12, "test": 12}
    evidence = measure(pairs)
    for a, b in (pairs[0], pairs[-1]):
        rule = prior(evidence, b)
        assert rule["count"] == (24 if a["split"] == "train" else 36)
        assert b["operator"] not in rule["sources"]
        assert set(rule["sources"]).issubset({"SIM-H01", "SIM-H02", "SIM-H03"})
        assert prior([e for e in evidence if e["split"] == "train"], b) == rule
        g = graph(b, rule)
        assert (len(g["nodes"]), len(g["edges"])) == (16, 22)
    with pytest.raises(ValueError, match="跨集合"):
        validate_pairs(
            [*records[:-1], dict(records[-1], operator=records[0]["operator"])]
        )
    with pytest.raises(ValueError, match="缺失配对"):
        validate_pairs(records[:-1])


def test_unknown_depth_is_not_a_zero_label(records):
    rows = [dict(r, mask=[True, True, False, False, False]) for r in records]
    bank = measure(validate_pairs(rows))
    assert bank[0]["delta"][4:] == [None] * 3
    assert prior(bank, rows[-1])["support"][4:] == [0.0] * 3
    with pytest.raises(ValueError, match="三维"):
        retarget(rows[0]["q"], "straight", 140, rows[0]["mask"])


def test_knowledge_to_continuous_trajectory(records):
    sample = records[-1]
    x, edges = tensors(graph(sample, prior(measure(validate_pairs(records)), sample)))
    model = SplinePolicy().eval()
    with torch.no_grad():
        tokens = model.encoder(x[None], edges[None])
        assert tokens.shape == (1, 4, 48)
        q, log_t, coeff = model(
            tokens,
            torch.zeros(1, 3, 64, 96),
            torch.tensor([sample["region"]]),
            details=True,
        )
    assert coeff.shape == (1, 32, 5)
    assert q.shape == (1, N, 5)
    assert torch.isfinite(log_t).all()
    dense = basis(32, 641)
    torch.testing.assert_close(dense.sum(-1), torch.ones(641))
    reconstructed = dense[::8] @ coeff
    t = torch.linspace(0, 1, N)
    reconstructed[:, :, 0] = t + reconstructed[:, :, 0] * 4 * t * (1 - t)
    torch.testing.assert_close(reconstructed, q)
    assert (q[0, 0, 0].item(), q[0, -1, 0].item()) == (0, 1)


def test_rollout_and_geometry_are_reproducible(records):
    row = records[-1]
    inputs = [dict(row, reference=row["q"])]
    frames = []
    scores, path = rollout(None, inputs, 81, observe=lambda i, *_: frames.append(i))
    _, repeated = rollout(None, inputs, 81)
    torch.testing.assert_close(path, repeated)
    assert scores["ade"] > 0 and frames == list(range(N))
    space = retarget(path[0].numpy(), row["geometry"], 140, row["mask"])
    assert np.shape(space["xyz_mm"]) == (N, 3)
    np.testing.assert_allclose(np.linalg.norm(space["axis"], axis=1), 1, atol=1e-6)


def test_caption_is_linked_to_exact_version(tmp_path):
    rec = Records(root=tmp_path, study=tmp_path)
    model = tmp_path / "WLD-RUA-test"
    ledger = rec.archive / "ledger.jsonl"
    source = rec.archive / "text.jsonl"
    save(ledger, [{"id": "clip", "sha256": "same", "quality": "partial"}], lines=True)
    frame = rec.archive / "still.png"
    frame.write_bytes(b"image bytes")
    save(
        source,
        [
            {
                "id": "clip",
                "sha256": "same",
                "image": "still.png",
                "image_hash": digest(frame),
            }
        ],
        lines=True,
    )
    assert b"\r" not in source.read_bytes()
    save(model / "result.json", {"caption_sha256": digest(source)})
    assert rec.caption_image(model, "clip") == frame
    frame.write_bytes(b"changed")
    with pytest.raises(ValueError):
        rec.caption_image(model, "clip")
    save(source, [], lines=True)
    assert rec.caption_source(model) is None
    with pytest.raises(ValueError):
        rec.current_clip("../outside")
    save(rec.work / "tracks" / "clip.json", {"sha256": "same", "quality": "whole"})
    assert rec.current_clip("clip")["quality"] == "whole"
    assert load_rows(ledger)[0]["quality"] == "partial"


def test_pilot_report_is_scoped_to_one_job(tmp_path):
    rec = Records(root=tmp_path, study=tmp_path)
    assert report(rec, "", None)["runs"] == []
    directory = rec.work / "jobs" / "JOB-2"
    state = {"job": "pilot", "status": "running", "id": directory.name, "phase": "tune"}
    save(directory / "status.json", state)
    save(directory.parent / "JOB-3/status.json", {"job": "train"})
    steps = directory / "tune/steps.jsonl"
    save(steps, [{"step": 1, "total": 9}], lines=True)
    with steps.open("ab") as out:
        out.write(b'{"step":2')
    report1 = report(rec, "", state)
    assert report1["runs"] == ["JOB-2"]
    assert report1["steps"] == [{"step": 1, "total": 9}]
    assert report1["status"]["status"] == "running"
    assert report(rec, "JOB-2", None)["status"]["status"] == "interrupted"
    for bad in ("../JOB-2", "JOB-3"):
        with pytest.raises(FileNotFoundError):
            report(rec, bad, None)
        with pytest.raises(FileNotFoundError):
            frame(rec, bad, "clip")

    save(rec.archive / "ledger.jsonl", [{"id": "clip", "sha256": "v1"}], lines=True)
    media = directory / "captions"
    media.mkdir()
    image = media / "m.png"
    image.write_bytes(b"proof")
    text = media / "text.jsonl"
    save(
        text,
        [
            {
                "id": "clip",
                "sha256": "v1",
                "caption": "shot",
                "image": image.name,
                "image_hash": digest(image),
            }
        ],
        lines=True,
    )
    data = directory / "samples/demonstrations.jsonl"
    save(data, [{"id": "demo", "seam_mm": 100, "q": [[0, 0, 0]]}], lines=True)
    save(
        directory / "tune/all.jsonl",
        [{"id": "demo", "reference": [[0, 0.1, 0]]}],
        lines=True,
    )
    save(
        directory / "pilot.json",
        {"text_sha256": digest(text), "data_sha256": digest(data)},
    )
    assert frame(rec, "JOB-2", "clip") == image
    report2 = report(rec, "JOB-2", state)
    assert report2["captions"][0]["caption"] == "shot"
    assert report2["predictions"][0]["target"] == [[0, 0, 0]]
    save(text, [], lines=True)
    with pytest.raises(ValueError):
        frame(rec, "JOB-2", "clip")
    with pytest.raises(ValueError):
        report(rec, "JOB-2", state)
