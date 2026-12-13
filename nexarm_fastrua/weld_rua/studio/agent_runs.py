"""Public, read-only projections of version-bound training artefacts."""
import os
from ..files import read, digest, key, inside


def get(rec, uid="", part="state", epoch=""):
    root = rec.work / "policy-runs"
    if not (root / "latest.json").exists():
        return None
    uid = key(uid or read(root / "latest.json")["id"])
    if not uid.startswith("WLD-VLA-"):
        raise ValueError("未知策略")
    path = inside(root, uid)
    state = read(path / "state.json")
    if state["id"] != uid:
        raise ValueError("训练编号不一致")
    if part == "state":
        timing = path / "timings.json"
        state["timings"] = read(timing) if timing.is_file() else []
        bench = path / "benchmarks.json"
        state["benchmarks"] = read(bench) if bench.is_file() else None
        state["control"] = None
        pid = state.pop("pid", None)
        if state["status"] == "running" and pid and os.name == "posix":
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                state.update(status="error", error="训练进程已离线")
        state["runs"] = [
            p.parent.name
            for p in sorted(
                root.glob("WLD-VLA-*/state.json"),
                key=lambda p: p.stat().st_mtime_ns,
                reverse=True,
            )
            if p.parent == path or read(p)["status"] == "complete"
        ]
        cp = path / "control" / "state.json"
        if cp.exists():
            control = read(cp)
            if not control.get("control") or any(
                control[k] != state[k]
                for k in ("graph", "id", "corpus", "epochs", "seed")
            ):
                raise ValueError("对照版本不符")
            process = control.pop("pid", None)
            if control["status"] == "running" and process and os.name == "posix":
                try:
                    os.kill(process, 0)
                except ProcessLookupError:
                    control.update(status="error", error="对照进程已离线")
            state["control"] = control
        return state
    corpus = inside(rec.work / "agent-runs", key(state["corpus"]))
    if digest(corpus / "graph.json") != state["graph"]:
        raise ValueError("图谱已变化")
    if part == "graph":
        graph = read(corpus / "graph.json")
        if graph["id"] != state["corpus"]:
            raise ValueError("图谱编号不一致")
        return graph
    if part == "predictions":
        n = int(epoch or state["epoch"])
        if not 1 <= n <= state["epoch"]:
            raise ValueError("尚未提交该轮预测")
        data = read(path / f"predictions-{n}.json")
        if (data["id"], data["corpus"], data["epoch"]) != (uid, state["corpus"], n):
            raise ValueError("预测版本不一致")
        cp = path / "control" / f"predictions-{n}.json"
        if cp.is_file():
            ctrl = read(cp)
            if any(ctrl[k] != data[k] for k in ("id", "corpus", "epoch")):
                raise ValueError("对照版本不符")
            rows = {r["code"]: r for r in ctrl["rows"]}
            for row in data["rows"]:
                row["control"] = rows[row["code"]]["model"]
                row["independent"] = rows[row["code"]]["pred"]
        return data
    raise ValueError("未知记录")
