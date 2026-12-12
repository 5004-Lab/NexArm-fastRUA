"""Index trusted MP4 folders in place. The web API accepts only clip IDs."""

from __future__ import annotations

import argparse
import math
import re
import tempfile
from functools import lru_cache
from pathlib import Path

from ..files import DEFAULT, digest, inside, key, load_rows, read, save

PREFIX = "WLD-TEACH-"


@lru_cache(maxsize=3)
def _read(path, version):
    return read(path)


def catalog(work):
    path = work / "teaching/index.json"
    try:
        st = path.stat()
    except FileNotFoundError:
        return {"clips": {}}
    return _read(path, (st.st_ino, st.st_mtime_ns, st.st_size))


def resolve(work, uid, sha, playback):
    data = catalog(work)
    row = data["clips"][key(uid)]
    if row["sha256"] != sha:
        raise ValueError("素材版本已变化")
    path = inside(Path(data["directory"]), row["relative"])
    if not path.is_file() or path.stat().st_size != row["size"]:
        raise ValueError("教学原片已变化，请重建索引")
    if playback and row.get("preview_sha256"):
        return inside(work / "teaching/previews", uid + ".mp4"), row["preview_sha256"]
    return path, sha


def probe(path):
    import av

    with av.open(
        str(path), format="mov", options={"protocol_whitelist": "file"}
    ) as src:
        v = src.streams.video[0]
        v.thread_count = 2
        frame = next(src.decode(v), None)
        duration = float(
            v.duration * v.time_base
            if v.duration
            else (src.duration or 0) / av.time_base
        )
        if frame is None or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"没有可读视频帧或时长异常 {path.name}")
        return {
            "codec": v.codec_context.name,
            "width": frame.width,
            "height": frame.height,
            "end": duration,
            "audio": bool(src.streams.audio),
        }


def make_preview(path, target):
    """Retain original frame times and the AAC narration when transcoding HEVC."""
    import av

    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / "play.mp4"
        with (
            av.open(
                str(path), format="mov", options={"protocol_whitelist": "file"}
            ) as src,
            av.open(
                str(output), "w", format="mp4", options={"movflags": "+faststart"}
            ) as out,
        ):
            v = src.streams.video[0]
            v.thread_count = 2
            dst = out.add_stream("libx264", rate=v.average_rate or 30)
            dst.width, dst.height = v.width, v.height
            dst.pix_fmt = "yuv420p"
            dst.codec_context.time_base = dst.time_base = v.time_base
            dst.codec_context.thread_count = 4
            dst.options = {"crf": "19", "preset": "veryfast"}
            streams = [v]
            if src.streams.audio:
                audio = src.streams.audio[0]
                streams.append(audio)
                track = out.add_stream_from_template(audio)
            for packet in src.demux(*streams):
                if packet.stream.index == v.index:
                    for frame in packet.decode():
                        out.mux(dst.encode(frame))
                elif packet.dts is not None:
                    packet.stream = track
                    out.mux(packet)
            out.mux(dst.encode(None))
        meta = probe(output)
        orig = probe(path)
        if meta["audio"] != orig["audio"] or abs(meta["end"] - orig["end"]) > 0.1:
            raise ValueError(f"播放副本音轨或时长异常 {path.name}")
        output.replace(target)
    return digest(target)


def _natural(name):
    return [
        int(s) if s.isdecimal() else s.casefold()
        for s in re.split(r"(\d+)", name.as_posix())
    ]


def build(work, directory, manifest=None, partial=False):
    directory = directory.resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("请选择教学视频目录")
    expected = {r["path"]: r for r in load_rows(manifest)} if manifest else None
    paths = sorted(
        (p for p in directory.rglob("*") if p.is_file() and not p.is_symlink()),
        key=_natural,
    )
    previous = catalog(work)
    cache = (
        {r["relative"]: r for r in previous["clips"].values()}
        if previous.get("directory") == str(directory)
        else {}
    )
    clips = {}
    total = 0
    for p in paths:
        name = p.relative_to(directory).as_posix()
        if expected is not None and name not in expected:
            raise ValueError(f"清单未收录 {name}")
        path = inside(directory, name)
        st = path.stat()
        total += st.st_size
        is_video = p.suffix.lower() == ".mp4"
        old = cache.get(name)
        unchanged = old and (old["size"], old["modified_ns"]) == (
            st.st_size,
            st.st_mtime_ns,
        )
        sha = old["sha256"] if unchanged else digest(path)
        if expected is not None and (
            expected[name]["size"],
            expected[name]["sha256"],
        ) != (st.st_size, sha):
            raise ValueError(f"文件与传输清单不一致 {name}")
        if not is_video:
            continue
        uid = PREFIX + sha[:24]
        if uid in clips:
            raise ValueError(f"重复视频 {clips[uid]['relative']} / {name}")
        preview = work / "teaching/previews" / (uid + ".mp4")
        if unchanged and (not old.get("preview_sha256") or preview.is_file()):
            clips[uid] = old
            continue
        meta = probe(path)
        row = dict(
            id=uid,
            title=p.stem,
            relative=name,
            folder=p.parent.relative_to(directory).as_posix(),
            size=st.st_size,
            modified_ns=st.st_mtime_ns,
            dataset="teaching",
            source_id=sha[:12],
            kind="archive_rgb",
            scope="image_plane",
            source_sha256=sha,
            sha256=sha,
            start=0.0,
            split="archive",
            quality="pending",
            process="焊接教学",
            caption="",
            **meta,
        )
        if meta["codec"] != "h264":
            row["preview_sha256"] = make_preview(path, preview)
        clips[uid] = row
    if expected is not None and not partial and len(paths) != len(expected):
        raise ValueError(f"清单包含 {len(expected)} 个文件，实际读取 {len(paths)} 个")
    if not clips:
        raise ValueError("当前目录没有可用视频，原索引未更改")
    info = {
        "files": len(paths),
        "bytes": total,
        "videos": len(clips),
        "seconds": sum(r["end"] for r in clips.values()),
        "previews": sum("preview_sha256" in r for r in clips.values()),
    }
    save(
        work / "teaching/index.json",
        dict(directory=str(directory), clips=clips, **info),
    )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--partial", action="store_true", help="Index completed files during a transfer"
    )
    args = parser.parse_args()
    print(build(args.root / "live", args.directory, args.manifest, args.partial))
