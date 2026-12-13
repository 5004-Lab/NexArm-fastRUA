"""One warm, serialized CUDA policy. Only image and prefix are visible to prediction."""
import base64
import gc
import io
import threading
import time
from ..files import digest, key, read, inside, save


def observations(data):
    import numpy as np
    from PIL import Image

    xy = np.asarray(data["xy"], dtype=float)
    if xy.shape != (32, 2) or not np.isfinite(xy).all():
        raise ValueError("需提供 32 × 2 个有限画幅坐标")
    try:
        raw = base64.b64decode(data["jpeg"], validate=True)
        with Image.open(io.BytesIO(raw), formats=["JPEG"]) as im:
            if im.width * im.height > 16000000:
                raise ValueError("图像体积过大")
            image = im.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise ValueError("请使用 JPEG 前段画面") from e
    return image, xy


def replay(folder, corpus, state, code):
    path = folder / "prefix.json"
    if digest(path) != state["prefix"]:
        raise ValueError("观测前段版本不一致")
    r = read(path)[key(code)]
    image = corpus / "frames" / (key(r["id"]) + ".jpg")
    if digest(image) != r["frame_sha256"]:
        raise ValueError("前段图像摘要不符")
    return dict(jpeg=base64.b64encode(image.read_bytes()).decode(), xy=r["xy"])


def bundle(rec, uid):
    folder = inside(rec.work / "policy-runs", key(uid))
    state = read(folder / "state.json")
    if (
        state["status"] != "complete"
        or state.get("schema") != "skill-topology-v2"
        or state["id"] != uid
    ):
        raise ValueError("请选择已完成训练的拓扑策略")
    corpus = inside(rec.work / "agent-runs", key(state["corpus"]))
    return folder, corpus, state


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.net = None
        self.signature = None

    def release(self):
        if self.net is not None:
            import torch

            self.net = None
            self.signature = None
            gc.collect()
            torch.cuda.empty_cache()

    def load(self, rec, folder, corpus, state):
        import torch
        from ..learning.graph_vla import JointPolicy

        self.release()
        path = corpus / "prior.json"
        if digest(path) != state["prior"]:
            raise ValueError("技能先验摘要不一致")
        for name, checksum in state["weights"].items():
            if digest(inside(folder, name)) != checksum:
                raise ValueError("权重版本不一致")
        prior = read(path)
        if prior.get("schema") != "skill-topology-v2" or any(
            e["split"] != "train" for e in prior["edges"]
        ):
            raise ValueError("技能先验分区不符")
        net = JointPolicy(rec, corpus, prior, folder / "adapter")
        if net.rua.sha != state["base"]:
            raise ValueError("基座版本不符")
        net.head.load_state_dict(
            torch.load(folder / "queries.pt", map_location="cpu", weights_only=True)
        )
        net.rua.eval()
        net.head.eval()
        self.net = net
        self.signature = (state["id"], state["prior"], state["weights"])

    def predict(self, rec, uid, code=None, external=None):
        start = time.perf_counter()
        folder, corpus, state = bundle(rec, uid)
        data = replay(folder, corpus, state, code) if code else external
        cold = self.signature != (uid, state["prior"], state["weights"])
        if cold:
            self.load(rec, folder, corpus, state)
        import torch

        torch.cuda.synchronize()
        t = time.perf_counter()
        image, xy = observations(data)
        with torch.no_grad():
            pred = self.net(
                {"code": None},
                torch.as_tensor(xy, dtype=torch.float32, device="cuda"),
                image=image,
            )
            if not torch.isfinite(pred).all():
                raise ValueError("无法生成有效轨迹")
            result = pred.cpu().tolist()
        finish = time.perf_counter()
        item = dict(
            id=uid,
            code=code,
            prior=state["prior"],
            cold=cold,
            paths=len(self.net.prior["chains"]),
            policy_ms=round((finish - t) * 1000, 2),
            total_ms=round((finish - start) * 1000, 2),
            at=time.time(),
        )
        # Retain timing only. Never persist user frames or trajectories.
        path = folder / "timings.json"
        log = read(path) if path.exists() else []
        save(path, (log + [item])[-100:])
        return dict(**item, pred=result, observed=xy.tolist())
