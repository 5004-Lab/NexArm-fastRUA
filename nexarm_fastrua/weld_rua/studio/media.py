"""Content-addressed local video ingestion shared by HTTP and the batch command."""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

from ..files import digest, save


@contextmanager
def exclusive(work):
    """OS lock released on process exit. Also covers the stand-alone batch runner."""
    with (work / "discovery.lock").open("a+b") as fp:
        try:
            if os.name == "nt":
                import msvcrt

                fp.seek(0)
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("经验库正在更新，请稍后重试") from exc
        yield


def preview(path, output):
    import av

    with path.open("rb") as f:
        head = f.read(16)
    if head[4:8] in (b"ftyp", b"wide", b"mdat", b"moov", b"free"):
        fmt = "mov"
    elif head.startswith(b"RIFF") and head[8:12] == b"AVI ":
        fmt = "avi"
    elif head[:4] == bytes.fromhex("1a45dfa3"):
        fmt = "matroska"
    else:
        raise ValueError("无法识别视频容器，请使用 MP4、MOV、AVI、MKV 或 WebM")
    rate = 15
    count = 0
    with av.open(str(path), format=fmt, options={"protocol_whitelist": "file"}) as src:
        if not src.streams.video:
            raise ValueError("文件没有视频流")
        stream = src.streams.video[0]
        fps = float(stream.average_rate or rate)
        if not 0 < stream.width * stream.height <= 40_000_000:
            raise ValueError("视频尺寸不可用")
        ratio = min(1.0, 960 / max(stream.width, stream.height))
        with av.open(
            str(output), "w", format="mp4", options={"movflags": "+faststart"}
        ) as out:
            dst = out.add_stream("libx264", rate=rate)
            dst.width, dst.height = [
                max(2, round(x * ratio / 2) * 2) for x in (stream.width, stream.height)
            ]
            dst.pix_fmt = "yuv420p"
            dst.options = {"crf": "17", "preset": "veryfast"}
            dst.time_base = Fraction(1, 90000)
            dst.codec_context.time_base = Fraction(1, 90000)
            for i, frame in enumerate(src.decode(stream)):
                now = frame.time if frame.time is not None else i / fps
                if i == 0:
                    start = now
                    last = -1.0
                    next_time = 0.0
                t = now - start
                if t + 1e-6 < next_time or t <= last:
                    continue
                img = frame.reformat(
                    width=dst.width, height=dst.height, format="yuv420p"
                )
                img.time_base = Fraction(1, 90000)
                img.pts = round(t * 90000)
                out.mux(dst.encode(img))
                count += 1
                last = t
                next_time = (int(t * rate + 1e-5) + 1) / rate
            out.mux(dst.encode(None))
    if count < 2:
        raise ValueError("有效帧不足")
    return last + 1 / min(fps, rate)


def ingest(rec, path, filename):
    """Commit only complete, decodable media. Raw bytes never become a public URL."""
    root = rec.work / "library"
    root.mkdir(parents=True, exist_ok=True)
    hash_id = digest(path)
    uid = "WLD-VID-" + hash_id[:24]
    dest = root / uid

    def reuse(r):
        if not r.get("imported") and r.get("quality") not in ("whole", "partial"):
            from ..files import key

            save(
                rec.work / "included" / (key(r["id"]) + ".json"),
                {"sha256": r["sha256"]},
            )
        return {"id": r["id"], "duplicate": True, "file": filename}

    def existing():
        for r in rec.clips().values():
            if hash_id == r.get("sha256") or (
                r.get("imported") and hash_id == r.get("source_sha256")
            ):
                return reuse(r)

    if duplicate := existing():
        return duplicate
    with tempfile.TemporaryDirectory(dir=rec.work) as temp:
        folder = Path(temp) / uid
        folder.mkdir()
        shutil.copyfile(path, folder / "original.bin")
        if digest(folder / "original.bin") != hash_id:
            raise ValueError("导入过程中视频已被修改")
        video = folder / "video.mp4"
        try:
            duration = preview(folder / "original.bin", video)
        except (OSError, ValueError, OverflowError, IndexError) as exc:
            raise ValueError("无法解码视频，请检查文件和编码格式") from exc
        sha = digest(video)
        title = Path(filename.replace(chr(92), "/")).name[:180]
        row = {
            "id": uid,
            "title": title,
            "source_id": hash_id[:8],
            "start": 0.0,
            "end": round(duration, 5),
            "source_sha256": hash_id,
            "sha256": sha,
            "kind": "archive_rgb",
            "scope": "image_plane",
            "quality": "pending",
            "split": "unassigned",
            "process": "",
            "caption": "",
            "reason": "等待工作点跟踪",
            "imported": True,
        }
        save(folder / "record.json", row)
        with exclusive(rec.work):
            if duplicate := existing():
                return duplicate
            for c in rec.clips().values():
                if c["sha256"] == sha:
                    return reuse(c)
            folder.rename(dest)
    return {"id": uid, "duplicate": False, "file": title}
