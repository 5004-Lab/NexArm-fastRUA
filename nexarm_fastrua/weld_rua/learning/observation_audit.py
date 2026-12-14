"""Reproduce RAFT observations and audit them; no coordinates corrected or removed."""

import argparse
from bisect import bisect_left
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn.functional import grid_sample

from ..experience.agent import FLOW, tracker
from ..files import digest, read, save
from ..studio.records import Records


def frames(path, row):
    # Decode the exact stored PTSs, not an interpolated time grid.
    times = row["times"]
    with av.open(str(path)) as src:
        st = src.streams.video[0]
        offset = st.start_time or 0
        src.seek(offset + int(times[0] / float(st.time_base)), stream=st)
        images = []
        for f in src.decode(st):
            t = float((f.pts - offset) * st.time_base)
            pos = bisect_left(times, t - 1.0e-7)
            if pos == len(times):
                break
            if abs(times[pos] - t) > 1.0e-7:
                continue
            im = f.to_image().convert("RGB")
            im.thumbnail((512, 512), Image.Resampling.BILINEAR)
            images.append(im)
            if len(images) == 64:
                break
    if len(images) != 64 or images[0].size != (row["width"], row["height"]):
        raise ValueError("Video does not reproduce the archived sampling grid")
    return images


def background(pre, frame, seed, pos):
    # Exclude the foreground and the subtitle margins from translation checks.
    h, w = pre.shape
    ok = np.zeros_like(pre)
    ok[int(0.12 * h) : int(0.85 * h), int(0.05 * w) : int(0.95 * w)] = 255
    cv2.circle(ok, tuple(np.rint(seed).astype(int)), int(0.12 * max(w, h)), 0, -1)
    p = cv2.goodFeaturesToTrack(pre, 260, 0.008, 6, mask=ok)
    if p is None or len(p) < 12:
        return None
    v, s, _ = cv2.calcOpticalFlowPyrLK(pre, frame, p, None)
    u, b, _ = cv2.calcOpticalFlowPyrLK(frame, pre, v, None)
    keep = (
        (s * b).ravel().astype(bool)
        & (np.linalg.norm((p - u)[:, 0], axis=1) < 1.5)
        & (np.linalg.norm(v[:, 0] - pos, axis=1) > 0.1 * max(w, h))
    )
    p, v = p[keep, 0], v[keep, 0]
    if len(p) < 12:
        return None
    aff, inliers = cv2.estimateAffinePartial2D(p, v, ransacReprojThreshold=2.0)
    if aff is None or inliers.sum() < 12 or inliers.mean() < 0.6:
        return None
    span = np.ptp(p[inliers.ravel() > 0], axis=0) / [w, h]
    if min(span) < 0.2:
        return None
    return float(np.linalg.norm(aff @ np.r_[seed, 1] - seed))


def sample(flow, points):
    return grid_sample(flow, 2 * points[:, None] - 1, align_corners=True)[
        :, :, 0
    ].transpose(1, 2)


@torch.inference_mode()
def audit(net, imgs, row):
    w, h = imgs[0].size
    dim = [max(128, 8 * round(384 * k / max(w, h) / 8)) for k in (w, h)]
    a = (
        torch.tensor(
            np.stack([np.asarray(im.resize(dim)) for im in imgs]), device="cuda"
        )
        .permute(0, 3, 1, 2)
        .float()
        / 127.5
        - 1
    )
    size = a.new_tensor(dim) - 1
    px = a.new_tensor([w, h])
    p = a.new_tensor([row["plan"]["x"], row["plan"]["y"]]) / 1000
    delta = (
        a.new_tensor([[0.0, 0.0], [3.0, 0.0], [-3.0, 0.0], [0.0, 3.0], [0.0, -3.0]])
        / px
    )
    orig = p + delta
    ref = a.new_tensor(row["xy"])
    ys = [p[None, :]]
    fb = [0.0]
    spread = [0.0]
    for i, block in enumerate(a[1:].split(12)):
        first = a[:1].expand_as(block).contiguous()
        f = net(first, block)[-1]
        displacement = sample(f, orig.expand(len(block), -1, -1)) / size
        point = p + displacement[:, 0]
        ys.append(point)
        spread.extend(
            ((displacement[:, 1:] - displacement[:, :1]) * px)
            .norm(dim=2)
            .amax(1)
            .tolist()
        )
        backward = net(block, first)[-1]
        pos = ref[1 + 12 * i : 1 + 12 * i + len(block)]
        rev = sample(backward, pos[:, None])[:, 0] / size
        fb.extend(((pos + rev - p) * px).norm(dim=1).tolist())
    diff = ((torch.cat(ys) - ref) * px).norm(dim=1)
    if diff.max() > 0.5:
        raise ValueError(f"Reproduction error {diff.max().item()} px")
    old = np.asarray(row["xy"]) * [w, h]
    gray = [np.asarray(im.convert("L")) for im in imgs]
    bg = [0.0] + [
        background(gray[0], f, old[0], xy)
        for f, xy in zip(gray[1:], old[1:], strict=True)
    ]
    sat = []
    for f, (x, y) in zip(gray, old, strict=True):
        x, y = round(x), round(y)
        box = f[max(0, y - 5) : y + 6, max(0, x - 5) : x + 6]
        sat.append(float(np.mean(box >= 245)) if box.size else None)
    return {
        "code": row["code"],
        "target": row["plan"]["target"],
        "size": [w, h],
        "replay": float(diff.max()),
        "back": fb,
        "sensitivity": spread,
        "camera": bg,
        "saturation": sat,
    }


def main(live, out, model):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(17)
    rec = Records()
    rows = [
        r
        for r in read(live / "agent-runs/WLD-AGENT-1797177770/graph.json")["rows"]
        if r["split"] == "validation"
    ]
    net = tracker(model / FLOW)
    logs = []
    for r in rows:
        path = rec.video(r["video"])
        log = audit(net, frames(path, r), r)
        print(
            r["code"],
            log["replay"],
            np.median(log["back"]),
            np.max(log["back"]),
            flush=True,
        )
        logs.append(log)
    save(out / "audit.json", {"checkpoint": digest(model / FLOW), "rows": logs})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("live", "out", "model"):
        cli.add_argument(k, type=Path)
    main(**vars(cli.parse_args()))
