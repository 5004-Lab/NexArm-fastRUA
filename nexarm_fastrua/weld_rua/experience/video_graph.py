"""Versioned motion evidence and a separate, train-only relational prior."""
from collections import Counter, defaultdict
from itertools import groupby
import numpy as np
from ..files import save, digest

PRIMITIVES = ("推进", "正向横摆", "负向横摆", "停留")
CONTEXT = ("立焊", "立角", "平焊", "横焊", "仰焊", "角焊", "对接", "二保焊", "气保焊", "氩弧", "打底", "盖面")
FEATURES = ("advance", "amplitude", "frequency", "dwell")


def segment(trace):
    """Run-length encode dominant velocities, suppress single-frame flips."""
    if not trace:
        return []
    a = np.array(trace, float)
    t = a[:, 0]
    if len(t) < 2 or not np.all(np.isfinite(a)) or np.any(np.diff(t) <= 0):
        raise ValueError("无效观测序列")
    v = np.diff(a[:, 1:3], axis=0) / np.diff(t)[:, None]
    speed = np.linalg.norm(v, axis=1)
    state = np.where(abs(v[:, 0]) >= abs(v[:, 1]), 0, np.where(v[:, 1] > 0, 1, 2))
    state[speed <= 0.2 * np.quantile(speed, 0.75)] = 3
    for i in range(1, len(state) - 1):
        if state[i - 1] == state[i + 1]:
            state[i] = state[i - 1]
    rows = []
    for k, indices in groupby(range(len(state)), key=state.__getitem__):
        group = list(indices)
        i, j = group[0], group[-1] + 1
        rows.append(
            dict(
                kind=int(k),
                name=PRIMITIVES[k],
                start=t[i],
                end=t[j],
                ds=a[j, 1] - a[i, 1],
                dd=a[j, 2] - a[i, 2],
            )
        )
    return rows


def norm(a):
    return (a / np.maximum(a.sum(1, keepdims=True), 1e-8)).tolist()


def prior(rows, classes):
    """No validation frequencies, primitives, metadata or text can affect these tensors."""
    rows = [r for r in rows if r["split"] == "train"]
    if not rows:
        raise ValueError("无可训练样本")
    duration = np.zeros((len(classes), 4))
    transitions = np.zeros((4, 4))
    context = np.zeros((len(classes), len(CONTEXT)))
    source = defaultdict(set)
    for row in rows:
        i = classes.index(row["label"])
        for c in row["context"]:
            context[i, CONTEXT.index(c)] += 1
        prev = None
        for part in row["parts"]:
            k = part["kind"]
            duration[i, k] += part["end"] - part["start"]
            if prev is not None:
                transitions[prev, k] += 1
                source[prev, k].add(row["video"])
            prev = k
    links = [
        dict(
            before=PRIMITIVES[j],
            after=PRIMITIVES[k],
            count=int(transitions[j, k]),
            sources=len(source[j, k]),
            probability=float(transitions[j, k] / transitions[j].sum()),
        )
        for j, k in zip(*np.nonzero(transitions))
    ]
    return dict(
        ids=[r["id"] for r in rows],
        classes=classes,
        primitives=PRIMITIVES,
        duration=norm(duration),
        transition=norm(transitions),
        context=norm(context),
        contexts=CONTEXT,
        links=links,
    )


def graph(data):
    nodes = {}
    edges = []
    observations = []
    rules = []
    contexts = defaultdict(list)

    def node(uid, name, kind, **attrs):
        nodes[uid] = dict(id=uid, name=name, kind=kind, **attrs)
        return uid

    def edge(a, b, label, **attrs):
        edges.append(dict(source=a, target=b, relation=label, **attrs))

    sources = {s["id"]: s for s in data["sources"]}
    for row in data["rows"]:
        s = sources[row["video"]]
        sid = node(s["id"], s["number"], "原片", sha256=s["sha256"])
        code = s["number"] + "-" + str(row["index"] + 1).zfill(2)
        rid = node(
            row["id"],
            code,
            "窗口",
            split=row["split"],
            start=row["start"],
            end=row["end"],
        )
        edge(sid, rid, "含有")
        label = row["label"]
        edge(rid, node(label, data["labels"][label], "识别"), "候选")
        seq = segment(row.get("trace"))
        text = [
            w
            for w in s["document"]
            if w["end"] > row["start"] and w["start"] < row["end"]
        ]
        context = [c for c in CONTEXT if any(c in w["text"] for w in text)]
        for c in context:
            edge(rid, node(c, c, "情境"), "文稿提及")
            if row["split"] == "train":
                contexts[c].append(row)
        obs = {
            k: row[k]
            for k in (
                "id",
                "video",
                "index",
                "label",
                "split",
                "start",
                "end",
                "reason",
                "features",
            )
        }
        obs.update(code=code, parts=seq, context=context, text=text)
        observations.append(obs)
        last = None
        for j, part in enumerate(seq):
            p = node(
                rid + "-" + str(j),
                part["name"],
                "动作段",
                **{k: v for k, v in part.items() if k in ("start", "end", "ds", "dd")}
            )
            edge(rid, p, "分解")
            edge(p, node("p" + str(part["kind"]), part["name"], "基元"), "归属")
            if last:
                edge(last, p, "后继")
            last = p
    for c, group in contexts.items():
        for name, n in Counter(r["label"] for r in group).items():
            members = [r for r in group if r["label"] == name]
            item = dict(
                context=c,
                label=name,
                n=n,
                total=len(group),
                support=len({r["video"] for r in members}),
                ids=[r["id"] for r in members],
            )
            rules.append(item)
            edge(c, name, "共现", count=n, total=len(group))
    learned = prior(observations, data["classes"])
    for item in learned["links"]:
        edge(
            "p" + str(PRIMITIVES.index(item["before"])),
            "p" + str(PRIMITIVES.index(item["after"])),
            "转移",
            **item
        )
    return dict(
        version=data["version"],
        motion_version=data["motion_version"],
        counts=data["counts"],
        labels=data["labels"],
        sources=[
            {k: s[k] for k in ("id", "number", "sha256")} for s in data["sources"]
        ],
        rows=observations,
        rules=rules,
        prior=learned,
        nodes=list(nodes.values()),
        edges=edges,
    )


def coordinates(observed):
    """Observed image plane, nothing fitted on future points, including the grid transform."""
    a = np.asarray(observed, float)[:, :3]
    t = a[:, 0]
    if len(t) < 8 or np.any(np.diff(t) <= 0) or not np.isfinite(a).all():
        raise ValueError("原始观测不连续")
    split = (t[0] + t[-1]) / 2
    chunks = []
    for mask in [t <= split, t > split]:
        b = a[mask]
        if len(b) < 3:
            raise ValueError("前后半段至少各需三个观测点")
        grid = np.linspace(b[0, 0], b[-1, 0], 32)
        xy = np.array([np.interp(grid, b[:, 0], v) for v in b[:, 1:].T]).T
        chunks.append(np.column_stack([grid, xy]))
    z = np.vstack(chunks)
    prefix = z[:32, 1:]
    direction = np.linspace(-1, 1, 32) @ prefix
    axis = direction / max(np.linalg.norm(direction), 1e-8)
    if np.linalg.norm(axis) < 0.99:
        raise ValueError("前缀无稳定方向")
    length = max(1.0, float(np.ptp(prefix, axis=0).max()))
    xy = (
        (z[:, 1:] - prefix[0])
        @ np.array([[axis[0], -axis[1]], [axis[1], axis[0]]])
        / length
    )
    return dict(
        points=xy.tolist(),
        times=z[:, 0].tolist(),
        scale=length,
        axis=axis.tolist(),
        origin=prefix[0].tolist(),
    )


def prepare(rec, out, expected):
    import cv2
    from ..studio.dataset import build
    from ..studio.technique import report

    data = build(rec)
    if expected and data["version"] != expected:
        raise ValueError("数据集版本已变化，请刷新")
    sources = {s["id"]: s for s in data["sources"]}
    check = lambda split: {
        sources[r["video"]]["sha256"] for r in data["rows"] if r["split"] == split
    }
    if (
        not check("train")
        or not check("validation")
        or check("train") & check("validation")
    ):
        raise ValueError("需要按来源互斥的训练和验证窗口")
    result = graph(data)
    save(out / "graph.json", result)
    save(out / "prior.json", result["prior"])
    save(out / "dataset.json", data)
    frames = out / "frames"
    frames.mkdir(exist_ok=True)
    xy = []
    for sid, s in sources.items():
        m = report(rec, sid)
        if m["sha256"] != s["sha256"]:
            raise ValueError("视频摘要不一致")
        cap = cv2.VideoCapture(str(rec.video(sid)))
        try:
            for r in result["rows"]:
                if r["video"] != sid or r["split"] not in ("train", "validation"):
                    continue
                seg = m["segments"][r["index"]]
                if (seg["start"], seg["end"], seg["label"]) != (
                    r["start"],
                    r["end"],
                    r["label"],
                ):
                    raise ValueError("窗口与观测版本不一致")
                record = coordinates(seg["observed"])
                target = record["times"][15]
                cap.set(cv2.CAP_PROP_POS_MSEC, target * 1000)
                ok, image = cap.read()
                ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                dest = frames / (r["id"] + ".jpg")
                if (
                    not ok
                    or not record["times"][0] <= ts <= record["times"][31]
                    or not cv2.imwrite(str(dest), image)
                ):
                    raise ValueError("前缀图像读取失败 " + r["code"] + " " + str(ts))
                record.update(
                    id=r["id"],
                    split=r["split"],
                    video=sid,
                    code=r["code"],
                    frame_time=ts,
                    frame_sha256=digest(dest),
                )
                xy.append(record)
        finally:
            cap.release()
    save(out / "tracks.json", xy)
    return result, xy
