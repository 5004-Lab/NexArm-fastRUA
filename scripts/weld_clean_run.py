"""Create an isolated, traceable cleaning release and refit on exactly that partition."""
import argparse
import collections
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nexarm_fastrua.weld_rua.files import digest, read, save, key
from nexarm_fastrua.weld_rua.studio.records import Records
from nexarm_fastrua.weld_rua.experience.semantic_graph import knowledge
from nexarm_fastrua.weld_rua.experience.kinematics import decompose


def manuscript(lines, lo, hi):
    out, seen = [], set()
    for v in sorted(lines or [], key=lambda t:t["start"]):
        txt = " ".join(unicodedata.normalize("NFKC", v.get("text") or "").split())
        if not txt or not all(math.isfinite(v[k]) for k in ("start", "end")):
            continue
        a, b = max(lo, v["start"]), min(hi, v["end"])
        token = (v.get("source"), txt, a, b)
        if a < b and token not in seen:
            out.append(dict(v, text=txt, start=a, end=b))
            seen.add(token)
    return out


def issues(row):
    xy, t = row["xy"], row["times"]
    if len(xy) != 64 or len(t) != 64 or any(len(p) != 2 for p in xy):
        return ["length"]
    if not all(math.isfinite(v) for v in t + [z for p in xy for z in p]):
        return ["nonfinite"]
    reasons = []
    if any(a >= b for a,b in zip(t,t[1:])):
        reasons.append("timestamp")
    if any(min(p)<0 or max(p)>1 for p in xy):
        reasons.append("out_of_frame")
    if max(math.dist(a,b) for a,b in zip(xy,xy[1:])) > .25:
        reasons.append("jump")
    if len({tuple(p) for p in xy}) == 1:
        reasons.append("constant")
    return reasons


def create(rec, src, dest):
    graph = read(src / "graph.json")
    audit = read(rec.work / "audits/corpus-evidence.json")
    images = {r["id"]:r for r in audit["rows"]}
    reject, keep, windows = [], [], set()
    active = collections.defaultdict(set)
    for r in graph["rows"]:
        if r["split"] in ("train", "validation"):
            active[r["sha256"]].add(r["split"])
    (dest / "frames").mkdir(parents=True)
    text_removed = 0
    for r in graph["rows"]:
        reason = issues(r)
        frame = src / "frames" / (key(r["id"])+".jpg")
        if not frame.is_file() or digest(frame)!=r["frame_sha256"]:
            reason.append("frame")
        if len(active[r["sha256"]]) > 1:
            reason.append("leak")
        record = images.get(r["video"])
        if not record or not record["frame"]:
            reason.append("decode")
        elif max(record["frame"][1:3]) >= .995:
            reason.append("empty")
        win = (r["sha256"],r["start"],r["end"])
        if win in windows:
            reason.append("duplicate")
        if reason:
            reject.append(dict(code=r["code"], split=r["split"], reasons=reason,
                               outside=sum(min(p)<0 or max(p)>1 for p in r["xy"])))
            continue
        windows.add(win)
        clean = manuscript(r["document"], r["times"][0], r["times"][-1])
        text_removed += len(r["document"])-len(clean)
        r["document"] = clean
        shutil.copy2(frame,dest/"frames"/frame.name)
        keep.append(r)
    train = [r for r in keep if r["split"]=="train"]
    valid = [r for r in keep if r["split"]=="validation"]
    if not train or not valid:
        raise ValueError("Empty partition after filtering")
    # Refit every state statistic without flagged trajectories. Preserve the
    # original language decisions, which remain automatic interpretations.
    model = decompose(keep)
    save(dest/"prior.json",knowledge(train))
    meta=dict(origin=src.name,total=len(graph["rows"]),rejected=reject,kept=len(keep),
              train=len(train),validation=len(valid),text_removed=text_removed,
              source_digest=digest(src/"graph.json"),rule="qc1")
    g = dict(graph,**knowledge(keep))
    g.update(rows=keep,kinetic=model,id=dest.name,cleaning=meta,
             prior_sha256=digest(dest/"prior.json"))
    save(dest/"graph.json",g)
    save(dest/"status.json",dict(stage="ready",processed=len(keep),graph_sha256=digest(dest/"graph.json")))
    for name, group in [("train",train),("validation",valid)]:
        save(dest/(name+".json"),[dict(code=r["code"],sha256=r["sha256"],frame=r["id"]+".jpg",
            x=r["xy"][:32],y=r["xy"][32:],times=r["times"],document=r["document"]) for r in group])
    save(dest/"quality.json",meta)
    print(meta,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--stage",choices=["clean","fit","control","bench","publish","all"],default="all")
    parser.add_argument("--tag",type=int,default=int(time.time()))
    args=parser.parse_args()
    rec=Records()
    live=rec.work
    staging=live/"audits"/("qc-"+str(args.tag))
    agent="WLD-AGENT-"+str(args.tag)
    run="WLD-VLA-"+str(args.tag)
    dest=staging/"agent-runs"/agent
    out=staging/"policy-runs"/run
    if args.stage in ("clean","all"):
        create(rec,live/"agent-runs"/key(args.source),dest)
    for stage in ["fit","control","bench"]:
        if args.stage not in (stage,"all"):
            continue
        code = "from nexarm_fastrua.weld_rua.learning."+("benchmarks" if stage=="bench" else "graph_vla")+" import run;"
        code += "from nexarm_fastrua.weld_rua.studio.records import Records;from pathlib import Path;r=Records();"
        code += f"r.work=Path({str(staging)!r});run(r,{agent!r},{run!r}"
        code += ")" if stage=="bench" else ",8,control="+str(stage=="control")+")"
        subprocess.run([sys.executable,"-u","-c",code],check=True)
    if args.stage in ("publish","all"):
        for folder in (out,out/"control"):
            state=read(folder/"state.json")
            if state["status"]!="complete" or state["graph"]!=digest(dest/"graph.json"):
                raise ValueError("Incomplete policy release")
        codes={r["code"] for r in read(dest/"graph.json")["rows"] if r["split"]=="validation"}
        for item in read(out/"benchmarks.json").values():
            if {r["code"] for r in item["rows"]}!=codes:
                raise ValueError("Benchmark membership changed")
        current=read(live/"policy-runs/latest.json")["id"]
        prev=read(live/"policy-runs"/current/"state.json")
        if prev["status"]!="complete" or prev["corpus"]!=args.source:
            raise RuntimeError("Active policy changed; retained staging release")
        for folder in (dest,out):
            target=live/folder.parent.name/folder.name
            if target.exists():
                raise FileExistsError(target)
        for folder in (dest,out):
            folder.rename(live/folder.parent.name/folder.name)
        save(live/"policy-runs/latest.json",dict(id=run))
        print("Published",run,flush=True)
