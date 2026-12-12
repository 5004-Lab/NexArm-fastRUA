"""Time-stamped OCR of the lower caption band; no transcript or filename as input."""

from __future__ import annotations

import re


class Captions:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR

        self.net = RapidOCR(
            intra_op_num_threads=1,
            inter_op_num_threads=1,
            det_limit_type="max",
            det_limit_side_len=576,
            use_cls=False,
            text_score=0.8,
        )

    def read(self, path):
        import av
        import cv2

        spans = []
        previous = {}
        with av.open(
            str(path), format="mov", options={"protocol_whitelist": "file"}
        ) as source:
            video = source.streams.video[0]
            video.thread_count = 1
            next_t = 0.0
            fps = float(video.average_rate or 25)
            for i, frame in enumerate(source.decode(video)):
                pts = frame.time if frame.time is not None else i / fps
                if i == 0:
                    origin = pts
                t = round(pts - origin, 4)
                if t + 0.0001 < next_t:
                    continue
                next_t = (int(t * 2 + 0.001) + 1) / 2
                image = frame.to_ndarray(format="bgr24")
                image = image[int(image.shape[0] * 0.54) :]
                if image.shape[1] > 960:
                    s = 960 / image.shape[1]
                    image = cv2.resize(
                        image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA
                    )
                detections, _ = self.net(image, use_cls=False)
                for quad, text, score in detections or []:
                    text = text.strip()
                    if not re.search("[一-龥]", text) or len(text) < 3 or score < 0.86:
                        continue
                    x = [a[0] for a in quad]
                    if max(x) < 0.35 * image.shape[1] or min(x) > 0.65 * image.shape[1]:
                        continue
                    last = previous.get(text)
                    if last and t - last["last"] <= 1.05:
                        last["last"] = t
                        last["score"] = max(last["score"], round(float(score), 3))
                    else:
                        item = {
                            "start": t,
                            "last": t,
                            "text": text,
                            "score": round(float(score), 3),
                        }
                        previous[text] = item
                        spans.append(item)
        for row in spans:
            row["end"] = round(min(t + 1 / fps, row.pop("last") + 0.5), 4)
        return spans
