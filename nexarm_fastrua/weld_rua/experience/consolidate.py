"""Repeat offline inference on the same frozen video observations."""
import argparse
import shutil
from ..studio.records import Records
from ..files import key, read, digest, save
from .agent import Agent, MODEL, cohort
from .semantic_graph import assemble


def rebuild(rec, source, target):
    base = rec.work / "agent-runs"
    old, new = base / key(source), base / key(target)
    if source == target or (new / "graph.json").exists():
        raise ValueError("请使用新的实验编号")
    if digest(old / "graph.json") != read(old / "status.json")["graph_sha256"]:
        raise ValueError("图版本不一致")
    manifest = cohort(read(old / "dataset.json"))
    known = {r["id"]: r for r in read(old / "graph.json")["rows"]}
    for r in manifest["rows"]:
        name = key(r["id"])
        row = read(old / "evidence" / (name + ".json"))
        if (
            any(known[name][k] != v for k, v in row.items())
            or digest(old / "frames" / (name + ".jpg")) != row["frame_sha256"]
        ):
            raise ValueError("观测材料版本不一致")
    new.mkdir(parents=True, exist_ok=True)
    for item in ("evidence", "frames"):
        shutil.copytree(old / item, new / item, dirs_exist_ok=True)
    save(new / "dataset.json", manifest)
    save(
        new / "origin.json",
        dict(source=source, graph_sha256=digest(old / "graph.json")),
    )
    assemble(Agent(rec.study / "00_protocol/models" / MODEL), manifest, new)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("target")
    a = p.parse_args()
    rebuild(Records(), a.source, a.target)
