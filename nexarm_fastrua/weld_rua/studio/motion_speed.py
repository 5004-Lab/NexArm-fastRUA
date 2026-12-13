"""Read time compression notices outside the normal lower subtitle band."""

import json
import re
import sys


def read_marks(video, sections):
    import cv2

    from .subtitles import Captions

    cv2.setNumThreads(1)
    ocr = Captions()
    cap = cv2.VideoCapture(video)
    results = []
    try:
        for a, b in sections:
            marks = []
            samples = 0
            for fraction in (0.15, 0.50, 0.85):
                t = a + (b - a) * fraction
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ok, img = cap.read()
                if not ok:
                    continue
                samples += 1
                items, _ = ocr.net(img[: int(img.shape[0] * 0.6)], use_cls=False)
                for _, text, score in items or []:
                    if score < 0.85 or not re.search(
                        r"\d+(?:\.\d+)?倍(?:速|加速|快放|慢放)|加速中|慢放中|快进中",
                        text,
                    ):
                        continue
                    marks.append(
                        {
                            "time": round(t, 3),
                            "text": text,
                            "score": round(float(score), 3),
                        }
                    )
                    break
            results.append({"samples": samples, "marks": marks})
    finally:
        cap.release()
    return results


if __name__ == "__main__":
    print(json.dumps(read_marks(sys.argv[1], json.load(sys.stdin))))
