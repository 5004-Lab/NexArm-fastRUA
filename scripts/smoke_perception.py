"""Read-only SAM3 segmentation on a real NexArm camera image."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from nexarm_fastrua import enable_upstream
from nexarm_fastrua.cameras import Cameras
from nexarm_fastrua.cli import load_config
from nexarm_fastrua.console import Console


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--camera", default="external")
    p.add_argument("--text", default="yellow screwdriver")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    enable_upstream()
    from rua_harness.vision.sam3_client import Sam3Client
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    config = load_config(args.config)
    console = Console(config)
    try:
        frame = Cameras(console, config).capture(args.camera, refresh=True)
        Image.fromarray(frame.rgb).save(output/"source.jpg")
        with Sam3Client(config["sam3_url"], timeout_s=180) as sam:
            t0 = time.perf_counter()
            masks = sam.segment(frame.rgb, text=args.text, min_score=.25)
            elapsed = time.perf_counter()-t0
        preview = frame.rgb.copy()
        for i, item in enumerate(masks):
            Image.fromarray(item.mask.astype(np.uint8)*255).save(output/f"mask-{i}.png")
            preview[item.mask] = (.5*preview[item.mask] + .5*np.array([255, 50, 50])).astype(np.uint8)
        Image.fromarray(preview).save(output/"overlay.jpg")
        report = {"camera": args.camera, "prompt": args.text, "seconds": elapsed,
                  "motion_executed": False, "detections": [{"score": m.score, "box": m.box, "area": m.area} for m in masks]}
        (output/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report))
    finally:
        console.close()


if __name__ == "__main__":
    main()
