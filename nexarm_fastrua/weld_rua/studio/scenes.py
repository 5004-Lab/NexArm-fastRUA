"""Local scene reports are separate from expert annotations and training data."""

from __future__ import annotations

import time
from hashlib import sha256

from ..files import key, read, save
from .perception import PROMPT

VISION = "Qwen3-VL-4B-Instruct"
SPEECH = "Silero VAD · SenseVoiceSmall"
OCR = "PP-OCRv4"
VERSION = "scene-v1-" + sha256((VISION + SPEECH + PROMPT).encode()).hexdigest()[:12]


def folder(work):
    return work / "scenes" / VERSION


def state(work):
    result = {}
    for role in ("video", "audio", "subtitles"):
        file = folder(work) / (role + ".json")
        if file.is_file():
            data = read(file)
            if time.time() - data["updated"] > 240:
                data["status"] = "offline"
            result[role] = data
    return result


def prioritize(rec, uid):
    row = rec.clips()[key(uid)]
    if row["kind"] != "archive_rgb":
        raise ValueError("请选择原始视频")
    save(
        folder(rec.work) / "priority.json",
        {"id": uid, "sha256": row["sha256"], "time": time.time()},
    )


def result_path(work, kind, sha):
    return folder(work) / kind / (key(sha) + ".json")


def lookup(work, kind, sha):
    path = result_path(work, kind, sha)
    if path.is_file():
        data = read(path)
        if data["sha256"] == sha and data["version"] == VERSION:
            return data
    return None


def caption_excerpt(lines, speech):
    """Remove transient, one-character OCR conflicts only with independent audio support."""
    excerpt = []
    for row in lines:
        text = row["text"]
        if row["score"] < 0.92:
            continue
        if (
            len(text) >= 6
            and text not in speech
            and not any(ch.isdigit() for ch in text)
            and any(
                other["score"] >= 0.92
                and abs(other["start"] - row["start"]) < 3
                and len(other["text"]) == len(text)
                and sum(a != b for a, b in zip(text, other["text"])) == 1
                and other["text"] in speech
                for other in lines
            )
        ):
            continue
        excerpt.append(text)
    return "，".join(dict.fromkeys(excerpt))


def report(rec, uid):
    row = rec.clips()[key(uid)]
    sha = row["sha256"]
    audio = lookup(rec.work, "audio", sha)
    vision = lookup(rec.work, "video", sha)
    subtitles = lookup(rec.work, "subtitles", sha)
    captions = (subtitles or {}).get("captions", [])
    windows = vision.get("windows", []) if vision else []
    utterances = audio.get("transcript") if audio else None
    for i, w in enumerate(windows):
        w["id"] = f"{uid}-V{i}"
        w["source_start"] = round(row["start"] + w["start"], 4)
        w["source_end"] = round(row["start"] + w["end"], 4)
        w["captions"] = [
            j
            for j, c in enumerate(captions)
            if c["start"] < w["end"] and c["end"] > w["start"]
        ]
        w["utterances"] = [
            j
            for j, u in enumerate(utterances or [])
            if u["start"] < w["end"] and u["end"] > w["start"]
        ]
        # Keep a readable, time-local teaching excerpt and retain both raw channels.
        speech = " ".join(utterances[j]["text"] for j in w["utterances"])
        subtitles_text = caption_excerpt([captions[j] for j in w["captions"]], speech)
        if subtitles_text:
            w["instruction_source"] = "ocr"
            w["instruction_text"] = subtitles_text
        elif w["utterances"]:
            w["instruction_source"] = "asr"
            w["instruction_text"] = speech
    return {
        "id": uid,
        "sha256": sha,
        "version": VERSION,
        "model": VISION,
        "ocr_model": OCR,
        "ocr_complete": bool(subtitles),
        "captions": captions,
        "speech_model": SPEECH,
        "precision": (vision or {}).get("precision"),
        "complete": bool(vision and vision.get("complete")),
        "missing_windows": (vision or {}).get("missing_windows", 0),
        "transcribed": bool(audio),
        "transcript": utterances,
        "windows": windows,
    }
