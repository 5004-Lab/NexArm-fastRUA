"""Read-only study routing. No torch, model loader or launcher in this process."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from .files import ARTIFACTS, DEFAULT, STUDY, VERSION, digest, inside, key, read

PAGES = ("methods", "method-clip", "method-scene", "method-artifact")


@lru_cache(maxsize=4)
def snapshot(folder: Path, expected: str):
    data = inside(folder, "dashboard.json")
    if digest(data) != expected:
        raise ValueError("研究快照摘要不一致")
    result = read(data)
    if result["schema"] != VERSION or result["id"] != folder.name:
        raise ValueError("研究快照版本不匹配")
    return result


def lookup(folder=None):
    if folder is not None:
        release = Path(folder).resolve(strict=True)
        expected = read(inside(release, "manifest.json"))["files"]["dashboard.json"]
    else:
        current = read(DEFAULT / "current.json")
        release = inside(DEFAULT / "releases", key(current["release"]))
        expected = current["hash"]
    return release, snapshot(release, expected)


def respond(handler, page, uid, requested):
    folder, view = lookup(handler.server.methods_root)
    if requested and requested != view["id"]:
        return handler.reply({"error": "研究版本已切换，请刷新页面"}, 409)
    archive = view.get("archive")
    media = None
    if archive:
        media = inside(STUDY / "04_dataset", key(archive["version"]) + "/videos")
    if page == "methods":
        return handler.reply(
            dict(
                **view,
                media_available=bool(media and media.is_dir()),
                standalone=handler.server.data is None,
            )
        )
    if page == "method-artifact" and uid in view["artifacts"]:
        return handler.media(inside(folder, ARTIFACTS[uid]), True)
    if page == "method-scene" and any(r["id"] == uid for r in view["items"]):
        return handler.media(inside(folder, "scenes/" + key(uid) + ".json"))
    if page == "method-clip" and media and any(r["id"] == uid for r in archive["items"]):
        return handler.media(inside(media, key(uid) + ".mp4"))
    return handler.reply({"error": "未找到对应的研究记录"}, 404)
