"""Read training artefacts at request time. No dependency on the export renderer."""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import Lock

from ... import ROOT
from ..files import DEFAULT, STUDY, digest, inside, key, load_rows, read, save
from . import teaching

_note_lock = Lock()


@lru_cache(maxsize=12)
def _index(path, stamp):
    return {row["id"]: row for row in load_rows(path)}


def index(path):
    st = path.stat()
    return _index(path, (st.st_mtime_ns, st.st_size))


@lru_cache(maxsize=24)
def _digest(path, stamp):
    return digest(path)


def checksum(path):
    return _digest(path, path.stat().st_mtime_ns)


def log_rows(file):
    if not file.exists():
        return []
    rows = []
    with file.open(encoding="utf8") as src:
        for line in src:
            if line.endswith("\n") and line.strip():
                rows.append(json.loads(line))
    return rows


def pick(d, fields):
    return {k: d.get(k) for k in fields.split()}


def catalog(root, prefix, expected):
    return [
        d
        for d in sorted(root.glob(prefix + "*"), reverse=True)
        if d.is_dir() and not d.is_symlink() and (d / expected).is_file()
    ]


class Records:
    def __init__(self, root=DEFAULT, config=None, study=STUDY, base=None):
        self.root = root.resolve()
        self.study = study.resolve()
        self.config = config or read(ROOT / "configs/weld_rua/live.json")
        self.dataset = inside(self.root, key(self.config["data"]))
        self.archive = inside(self.root, key(self.config["archive"]))
        self.collection = inside(self.root, key(self.config["collection"]))
        self.base = base or Path(
            os.environ.get(
                "WELD_RUA_BASE", ROOT.parent.parent / "models" / "Fast-RUA-4B-SFT"
            )
        )
        self.work = self.root / "live"
        self.work.mkdir(exist_ok=True, parents=True)

    def clips(self):
        ledger = self.archive / "ledger.jsonl"
        clips = dict(index(ledger)) if ledger.is_file() else {}
        clips.update(teaching.catalog(self.work)["clips"])
        for directory in catalog(self.work / "library", "WLD-VID-", "record.json"):
            row = read(directory / "record.json")
            if row["id"] == directory.name:
                clips[row["id"]] = row
        return clips

    def clip_list(self, rows=None):
        return [
            pick(
                r,
                "id caption process title quality source_id source_hash start end split imported dataset folder",
            )
            for r in (self.clips().values() if rows is None else rows)
            if r["kind"] == "archive_rgb"
        ]

    def video(self, uid, row=None, *, playback=False):
        uid = key(uid)
        r = row or self.clips()[uid]
        expected = r["sha256"]
        if uid.startswith(teaching.PREFIX):
            path, expected = teaching.resolve(self.work, uid, expected, playback)
        elif r.get("imported"):
            path = inside(self.work / "library", key(uid) + "/video.mp4")
        else:
            version = key(read(self.archive / "summary.json")["version"])
            path = inside(
                self.study / "04_dataset", version + "/videos/" + key(uid) + ".mp4"
            )
        if checksum(path) != expected:
            raise ValueError("视频与索引版本不一致")
        return path

    def samples(self):
        return index(self.dataset / "demonstrations.jsonl")

    def image(self, uid):
        r = self.samples()[key(uid)]
        path = inside(self.dataset, r["image"])
        if checksum(path) != r["image_hash"]:
            raise ValueError("工件图像摘要不符")
        return path

    def models(self):
        sha = checksum(self.dataset / "demonstrations.jsonl")
        return [
            d.name
            for d in catalog(self.root, "WLD-RUA-", "all.jsonl")
            if (d / "result.json").is_file()
            and read(d / "result.json")["data_sha256"] == sha
            and {"tokens", "controls", "language_state"}.issubset(
                next(iter(index(d / "all.jsonl").values()), {})
            )
        ]

    def model(self, name=None):
        uid = key(name or self.config["model"])
        if uid not in self.models():
            raise ValueError("该模型尚未完成训练及预测，或数据来源不同")
        return self.root / uid

    def policies(self, model):
        values = []
        sha = checksum(model / "all.jsonl")
        for run in catalog(self.root, "WLD-PPO-", "result.json"):
            report = read(run / "result.json")
            if report["predictions_sha256"] == sha and (run / "residual.pt").is_file():
                values.append(dict(name=run.name, **report))
        return values

    def overview(self):
        demos = self.samples()
        clips = [c for c in self.clips().values() if c["kind"] == "archive_rgb"]
        summary = read(self.archive / "summary.json")
        counts = Counter(row["quality"] for row in clips if not row.get("dataset"))
        summary.update(
            whole=counts["whole"],
            partial=counts["partial"],
            pending=counts["review"],
            image=counts["image"],
        )
        model = self.model()
        return {
            "archive": summary,
            "plan": read(self.collection / "plan.json"),
            "text": dict(
                Counter(r["split"] for r in index(self.archive / "text.jsonl").values())
            ),
            "clips": self.clip_list(clips),
            "samples": [
                pick(
                    r,
                    "id pair side geometry kind region condition split operator seam_mm duration",
                )
                for r in demos.values()
            ],
            "selected": model.name,
            "policy": self.config["policy"],
            "dataset": self.dataset.name,
            "models": self.models(),
            "can_generate": (self.base / "model.safetensors").is_file(),
            "kind": next(iter(demos.values()))["kind"],
            "pairs": dict(
                Counter(r["split"] for r in demos.values() if r["side"] == "A")
            ),
            "operators": len({r["operator"] for r in demos.values()}),
            "time": time.time(),
        }

    def annotations(self, uid):
        root = self.work / "notes" / key(uid)
        revisions = sorted(root.glob("*.json"), reverse=True)
        unique = {}
        for revision in revisions:
            n = read(revision)
            unique.setdefault((n["phase"], n["start"], n["end"]), n)
        return list(unique.values())

    def annotation(self, uid):
        self.clips()[key(uid)]
        items = self.annotations(uid)
        latest = {}
        for item in items:
            latest.setdefault(item["phase"], item)
        count = sum(1 for _ in (self.work / "notes" / uid).glob("*.json"))
        return {"latest": latest, "intervals": items, "revisions": count}

    def note(self, body):
        uid = key(body["id"])
        row = self.clips()[uid]
        fields = {}
        for name in ("phase", "condition", "primitive", "text", "reason", "reviewer"):
            x = body.get(name)
            if not isinstance(x, str) or not 1 <= len(x.strip()) <= 700:
                raise ValueError("请填写条件、阶段、动作、讲解、依据和记录人")
            fields[name] = x.strip()
        if fields["phase"] not in ("before", "during", "after"):
            raise ValueError("无效的操作阶段")
        if fields["primitive"] not in ("advance", "weave", "pause", "lift", "orient"):
            raise ValueError("无效的动作基元")
        a, b = float(body["start"]), float(body["end"])
        if not 0 <= a < b <= row["end"] - row["start"] + 0.005:
            raise ValueError("时间超出片段范围")
        approved = body.get("reviewed") is True
        if approved and len(fields["reviewer"]) < 2:
            raise ValueError("请填写审核人标识")
        note = dict(
            **fields,
            id=uid,
            source_sha256=row["source_sha256"],
            clip_sha256=row["sha256"],
            start=a,
            end=b,
            source_start=row["start"] + a,
            source_end=row["start"] + b,
            reviewed=approved,
            split=row["split"],
            trainable=approved and row["split"] == "train",
        )
        # Multiple annotations can arrive in the same system clock tick.
        folder = self.work / "notes" / uid
        with _note_lock:
            latest = max(
                (int(p.stem) for p in folder.glob("*.json") if p.stem.isdigit()),
                default=0,
            )
            rev = str(max(time.time_ns(), latest + 1))
            note["revision"] = rev
            save(folder / (rev + ".json"), note)
        return note

    def current_clip(self, uid):
        row = dict(self.clips()[key(uid)])
        local = self.work / "tracks" / (uid + ".json")
        if local.exists():
            tracked = read(local)
            if tracked["sha256"] == row["sha256"]:
                row.update(tracked)
        return row

    def clip(self, uid):
        row = self.current_clip(uid)
        if "points" not in row:
            points = self.archive / "evidence" / (uid + ".json")
            row["points"] = read(points) if points.exists() else []
        row["notes"] = self.annotation(uid)
        return row

    def dataset_pair(self, uid):
        from ..experience.graph import graph, measure, prior, validate_pairs
        from ..experience.motion import FEATURE_NAMES, FEATURES

        sample = self.samples()[key(uid)]
        pairs = validate_pairs(self.samples().values())
        bank = measure(pairs)
        relation = next(r for r in bank if r["pair"] == sample["pair"])
        examples = [self.samples()[k] for k in relation["clips"]]
        return {
            "graph": graph(sample, prior(bank, sample)),
            "relation": relation,
            "samples": [
                pick(
                    r,
                    "id description reason kind geometry condition side split q mask features duration region events seam_mm instruction",
                )
                for r in examples
            ],
            "features": FEATURES,
            "labels": FEATURE_NAMES,
        }

    def prediction(self, model, uid):
        uid = key(uid)
        if uid.startswith("GEN-"):
            request = self.work / "generations" / uid
            obj = read(request / "result.json")
            if obj["model"] != model.name:
                raise ValueError("请选择生成此轨迹的同一模型")
            req = obj["query"]
            orig = read(request / "input.json")
            return dict(
                id=uid,
                kind=obj["source"],
                mask=obj["observed"],
                reference=obj["prediction"],
                image_id=orig["image_id"],
                custom_image=orig["custom_image"],
                model=model.name,
                **pick(req, "instruction geometry condition region seam_mm"),
                **pick(
                    obj,
                    "features duration graph tokens controls language_state outside_geometry",
                ),
            )
        r = self.samples()[uid]
        p = index(model / "all.jsonl")[uid]
        if any(
            p[k] != r[k]
            for k in (
                "id",
                "kind",
                "side",
                "pair",
                "split",
                "mask",
                "geometry",
                "region",
            )
        ):
            raise ValueError("示范与预测不匹配")
        result = {
            **p,
            "graph": self.dataset_pair(uid)["graph"],
            "model": model.name,
            "image_id": uid,
            "custom_image": False,
            **pick(r, "condition instruction seam_mm"),
        }
        return result

    def caption_source(self, model):
        """Resolve the exact text supervision used by this checkpoint, including revised notes."""
        expected = read(model / "result.json").get("caption_sha256")
        if not expected:
            return None
        stamp = key(model.name).removeprefix("WLD-RUA-")
        for folder in (
            self.archive,
            self.work / "jobs" / ("JOB-" + stamp) / "captions",
        ):
            path = folder / "text.jsonl"
            if path.is_file() and checksum(path) == expected:
                return folder
        return None

    def caption_image(self, model, uid):
        source = self.caption_source(model)
        if source is None:
            raise FileNotFoundError
        return self.verified_frame(source, uid)

    def verified_frame(self, source, uid):
        row = index(source / "text.jsonl")[key(uid)]
        path = inside(source, row["image"])
        if (
            checksum(path) != row["image_hash"]
            or self.clips()[uid]["sha256"] != row["sha256"]
        ):
            raise ValueError("训练图文与原始视频版本不符")
        return path

    def history(self, model):
        m = self.model(model)
        histories = {
            "trajectory": log_rows(m / "epochs.jsonl"),
            "steps": log_rows(m / "steps.jsonl"),
        }
        init = self.root / key(self.config["baseline"])
        baseline = None
        if (init / "result.json").is_file():
            baseline = read(init / "result.json")
            if baseline["data_sha256"] != checksum(
                self.dataset / "demonstrations.jsonl"
            ):
                baseline = None
        policies = self.policies(m)
        folder = self.caption_source(m)
        clips = self.clips()
        captions = (
            [
                pick(r, "id caption split revisions")
                for r in index(folder / "text.jsonl").values()
                if r["id"] in clips and r["sha256"] == clips[r["id"]]["sha256"]
            ]
            if folder
            else []
        )
        return {
            "model": read(m / "result.json"),
            "name": m.name,
            "history": histories,
            "baseline": baseline,
            "captions": captions,
            "policies": policies,
            "generated": [
                r.name
                for r in catalog(self.work / "generations", "GEN-", "result.json")
                if read(r / "result.json")["model"] == m.name
            ],
        }

    def policy(self, model, name):
        uid = key(name)
        if uid not in {r["name"] for r in self.policies(model)}:
            raise ValueError("当前策略没有使用这组参考轨迹")
        return self.root / uid

    def progress(self, active=None):
        running = []
        now = time.time()
        for prefix in ("WLD-RUA-", "WLD-PPO-"):
            for folder in catalog(self.root, prefix, "epochs.jsonl") + [
                p
                for p in catalog(self.root, prefix, "progress.json")
                if not (p / "epochs.jsonl").exists()
            ]:
                current = (active or {}).get("output") == folder.name
                if (folder / "result.json").exists() and not current:
                    continue
                fp = folder / "progress.json"
                log = folder / "epochs.jsonl"
                src = fp if fp.exists() else log
                if not current and now - src.stat().st_mtime > 180:
                    continue
                hist = log_rows(log)
                running.append(
                    {
                        "name": folder.name,
                        "last": read(fp) if fp.exists() else (hist or [{}])[-1],
                        "stages": len(hist),
                        "history": hist,
                        "steps": log_rows(folder / "steps.jsonl")[-300:],
                    }
                )
        return running
