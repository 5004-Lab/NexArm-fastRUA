"""Start the existing GPU unit on demand and wait for both loaded models."""

import json
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


GPU_URL = "http://127.0.0.1:18880"
START_URL = "http://127.0.0.1:18881/api/sim/model/start"
GPU_UNIT = "nexarm-fastrua-gpu.service"


def request_start():
    command = ["systemctl", "--user", "start", "--no-block", GPU_UNIT]
    result = subprocess.run(command, text=True, capture_output=True, timeout=6)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "GPU 用户服务启动失败")


def healthy(url):
    try:
        with urlopen(url.rstrip("/") + "/health", timeout=1.5) as response:
            health = json.load(response)
        return health.get("ok") is True and bool(health.get("model")) and bool(health.get("sam3"))
    except (OSError, ValueError):
        return False


def ensure_models(url, notify, *, timeout=120):
    if healthy(url):
        notify("model_ready", "Fast-RUA 与 SAM3 已就绪。")
        return
    notify("model_loading", "正在 GPU 服务器加载 Fast-RUA 与 SAM3 权重。")
    try:
        request = Request(START_URL, method="POST", data=b"")
        with urlopen(request, timeout=9) as response:
            response.read()
    except HTTPError as error:
        try:
            reason = json.load(error).get("detail", str(error))
        except ValueError:
            reason = str(error)
        raise RuntimeError(f"GPU 模型启动失败：{reason}") from error
    except OSError as error:
        raise RuntimeError(f"无法连接 GPU 模型启动接口：{error}") from error
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if healthy(url):
            notify("model_ready", "Fast-RUA 与 SAM3 已就绪。")
            return
        time.sleep(1)
    raise RuntimeError(f"Fast-RUA 与 SAM3 在 {timeout} 秒内未就绪，请查看 GPU 推理服务日志。")
