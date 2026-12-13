"""OpenAI-compatible VLM transport shared by inference and teacher generation."""

import base64
from ipaddress import ip_address
import json
import math
import os
from pathlib import Path
from urllib.parse import urlsplit
import cv2
import numpy as np
import requests

DEFAULT_BASE_URL = "http://127.0.0.1:9001/v1"


def _pose(pan: float, tilt: float) -> tuple[float, float]:
    if not math.isfinite(pan) or not -90 <= tilt <= 90:
        raise ValueError("当前 Pan 必须有限，Tilt 必须在 [-90°, 90°] 内")
    return pan % 360, tilt


def _image_part(rgb: np.ndarray) -> dict:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError("模型图像必须是非空的三通道 uint8 RGB")
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("无法编码模型输入图像")
    data = base64.b64encode(encoded).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def _discover_model(session, base_url: str, model: str) -> str:
    response = session.get(f"{base_url}/models", timeout=10)
    response.raise_for_status()
    if model not in [item["id"] for item in response.json()["data"]]:
        raise ValueError(f"当前端点的 /models 未列出指定模型 {model}")
    return model


def _connection(backend: str, base_url: str | None, api_key: str | None) -> tuple[str, str | None]:
    if backend not in ("local", "remote", "lan", "cloud"):
        raise ValueError(f"未知 VLM 后端：{backend}")
    if backend == "lan" and (not base_url or api_key is not None):
        raise ValueError("LAN VLM 需要显式 API 地址，使用无认证连接")
    if backend == "cloud" and (not base_url or api_key not in (None, "EMPTY")):
        raise ValueError("Cloud VLM 需要显式 API 地址，仅使用 EMPTY 占位 Key")
    remote = backend == "remote"
    endpoint = base_url or (os.getenv("APRS_REMOTE_BASE_URL") if remote else DEFAULT_BASE_URL)
    if not endpoint:
        raise ValueError("请设置 APRS_REMOTE_BASE_URL 或提供 HTTPS API 地址")
    endpoint = endpoint.rstrip("/")
    url = urlsplit(endpoint)
    if not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("VLM API 地址必须包含主机，凭据请通过环境变量设置")
    if backend == "cloud":
        if url.scheme not in ("http", "https"):
            raise ValueError("Cloud VLM 需要 HTTP 或 HTTPS 地址")
        key = "EMPTY"
    elif backend == "lan":
        try:
            address = ip_address(url.hostname)
        except ValueError:
            raise ValueError("LAN VLM 地址须使用内网 IP") from None
        if url.scheme != "http" or not address.is_private or address.is_loopback or address.is_unspecified:
            raise ValueError("LAN VLM 需要内网 HTTP 地址")
        key = None
    elif remote:
        if url.scheme != "https":
            raise ValueError("远程 VLM 需要 HTTPS 地址")
        key = (api_key or os.getenv("DASHSCOPE_API_KEY", "")).strip()
        if not key:
            raise ValueError("远程 VLM 缺少 DASHSCOPE_API_KEY")
    else:
        if url.scheme not in ("http", "https") or url.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("本地 VLM 必须使用回环地址")
        key = api_key or os.getenv("ACTOR_API_KEY") or "EMPTY"
    return endpoint, key


def load_api_key(path: Path | None, backend: str) -> str | None:
    """读取指定后端的 JSON 凭据，错误消息省略文件内容。"""
    if path is None:
        return None
    field = "DASHSCOPE_API_KEY" if backend == "remote" else "ACTOR_API_KEY"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        raise ValueError(f"无法读取 VLM 配置 {path}，请检查路径、权限和 JSON 格式") from None
    key = config.get(field) if isinstance(config, dict) else None
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"请在 {path} 中填写 {field}")
    return key.strip()


def _session(api_key: str | None) -> requests.Session:
    session = requests.Session()
    # 延续历史调用的直连行为，禁止重定向转发凭据或图像。
    session.trust_env = False
    session.max_redirects = 0
    if api_key is not None:
        session.headers["Authorization"] = f"Bearer {api_key}"
    return session


def _redact(text: str, key: str | None) -> str:
    return text.replace(key, "[REDACTED]") if key not in (None, "EMPTY") else text
