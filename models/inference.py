"""按 APRS_SFT 训练协议执行一次主动视觉搜索决策。"""

from dataclasses import dataclass, field
from functools import cache
import json
import logging
import math
import re
import time

import numpy as np
from PIL import Image
import requests

from configs.paths import ACTION_CONTROL_INDEX, SPATIAL_DIR
from .actions import parse_action as parse_label
from .client import _connection, _discover_model, _image_part, _pose, _redact, _session
from .prompts import SYSTEM as SYSTEM_PROMPT


MODEL_NAME = "APRS-2B"
IMAGE_MIN_PIXELS = 65536
IMAGE_MAX_PIXELS = 737280
MAX_TOKENS = 64
ACTION_MODEL = "APRS-Action-200"
SPATIAL_MODEL = "APRS-Spatial-200"
DATASETS = {
    ACTION_MODEL: ACTION_CONTROL_INDEX,
    SPATIAL_MODEL: SPATIAL_DIR / "hos_train_spatial.jsonl",
}
REASONING_BLOCK = re.compile(r"\s*<reasoning>(.*?)</reasoning>", re.DOTALL)
ANSWER_BLOCK = re.compile(r"\s*<answer>(.*?)</answer>\s*", re.DOTALL)
LOG = logging.getLogger(__name__)


@cache
def load_system_prompt(model: str) -> str:
    if model == MODEL_NAME:
        return SYSTEM_PROMPT
    if model not in DATASETS:
        raise ValueError(f"未知 SFT 模型：{model}")
    path = DATASETS[model]
    if model == ACTION_MODEL:
        prompt = json.loads(path.read_text(encoding="utf-8"))["system"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path} 包含空的或无效的 System Prompt")
        return prompt
    prompts = set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            prompt = json.loads(line)["system"]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{path} 包含空的或无效的 System Prompt")
            prompts.add(prompt)
    if len(prompts) != 1:
        raise ValueError(f"{path} 必须包含唯一的 System Prompt")
    return prompts.pop()


def generation_parameters(model: str, *, max_tokens: int | None = None, temperature: float = 0.0,
                          top_p: float | None = None) -> dict:
    if model not in (MODEL_NAME, *DATASETS):
        raise ValueError(f"未知 SFT 模型：{model}")
    if max_tokens is None:
        max_tokens = 512 if model == SPATIAL_MODEL else MAX_TOKENS
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("--max-tokens 必须为正整数")
    if not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError("--temperature 须在 [0, 2] 内")
    options = {"max_tokens": max_tokens, "temperature": temperature}
    if top_p is None and model in DATASETS:
        top_p = 1.0
    if top_p is not None:
        if not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("--top-p 须在 (0, 1] 内")
        options["top_p"] = top_p
    return options


@dataclass(frozen=True)
class SFTAction:
    action: str
    delta_theta: float
    delta_phi: float
    target_pan: float
    target_tilt: float


@dataclass(frozen=True)
class Inference:
    model: str
    elapsed_seconds: float
    raw_response: str
    action: SFTAction | None
    validation_error: str | None
    backend: str
    usage: dict | None
    diagnostics: dict = field(default_factory=dict)


def parse_action(content: str, *, pan: float, tilt: float) -> SFTAction:
    pan, tilt = _pose(pan, tilt)
    if not isinstance(content, str):
        raise ValueError("模型没有返回文本 JSON")
    data = parse_label(content)
    if data == {"action": "stop"}:
        return SFTAction("stop", 0, 0, pan, tilt)
    theta, phi = data["delta_theta"], data["delta_phi"]
    target_tilt = tilt + phi
    if not -90 <= target_tilt <= 90:
        raise ValueError(f"目标 Tilt {target_tilt:g}° 超出机械范围")
    if phi == 0 and (theta == 0 or abs(tilt) == 90):
        raise ValueError("move 必须改变视轴方向")
    return SFTAction("move", theta, phi, (pan + theta) % 360, target_tilt)


def training_image(rgb: np.ndarray) -> Image.Image:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError("模型图像必须是非空的三通道 uint8 RGB")
    image = Image.fromarray(rgb)
    # 复现 LLaMA-Factory 的 Qwen3-VL 图像预缩放，patch 对齐及归一化由服务端处理。
    for budget, over_limit in ((IMAGE_MAX_PIXELS, True), (IMAGE_MIN_PIXELS, False)):
        pixels = image.width * image.height
        if (over_limit and pixels > budget) or (not over_limit and pixels < budget):
            scale = math.sqrt(budget / pixels)
            image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
    if min(image.size) < 28:
        image = image.resize((max(image.width, 28), max(image.height, 28)))
    if image.width > 200 * image.height:
        image = image.resize((180 * image.height, image.height))
    if image.height > 200 * image.width:
        image = image.resize((image.width, 180 * image.width))
    return image


def _training_image(rgb: np.ndarray) -> dict:
    return _image_part(np.asarray(training_image(rgb)))


def check_service(*, model: str = MODEL_NAME, api_key: str | None = None,
                  base_url: str | None = None, backend: str = "local", served_model: str | None = None) -> str:
    load_system_prompt(model)
    endpoint, key = _connection(backend, base_url, api_key)
    with _session(key) as session:
        return _discover_model(session, endpoint, served_model or model)


def build_messages(current_rgb: np.ndarray, egosphere_rgb: np.ndarray, target: str,
                   *, model: str = MODEL_NAME, system_prompt: str | None = None,
                   image_part=_training_image) -> list[dict]:
    if not target.strip() or "<image>" in target or "<|" in target:
        raise ValueError("目标描述不能为空，也不能包含图像占位符或模板标记")
    return [
        {"role": "system", "content": load_system_prompt(model) if system_prompt is None else system_prompt},
        {"role": "user", "content": [
            {"type": "text", "text": "Current observation: "},
            image_part(current_rgb),
            {"type": "text", "text": "\nEgoSphere: "},
            image_part(egosphere_rgb),
            {"type": "text", "text": f"\nReferring instruction: {target}"},
        ]},
    ]


def infer_action(current_rgb: np.ndarray, egosphere_rgb: np.ndarray, target: str, *, pan: float, tilt: float,
                 hfov: float | None = None, vfov: float | None = None,
                 api_key: str | None = None, timeout: float = 120,
                 model: str = MODEL_NAME, max_tokens: int | None = None, temperature: float = 0.0,
                 top_p: float | None = None, base_url: str | None = None,
                 backend: str = "local", served_model: str | None = None,
                 strict_response: bool = False, system_prompt: str | None = None,
                 seed: int | None = None) -> Inference:
    """发送按训练顺序排列的双图，返回原始响应和经过物理校验的动作。"""
    pan, tilt = _pose(pan, tilt)
    if hfov is not None or vfov is not None:
        if not (hfov is not None and vfov is not None and 0 < hfov < 180 and 0 < vfov < 180):
            raise ValueError("水平及垂直 FOV 须同时提供且在 (0°, 180°) 内")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("推理超时须为正的有限秒数")
    endpoint, key = _connection(backend, base_url, api_key)
    messages = build_messages(current_rgb, egosphere_rgb, target, model=model, system_prompt=system_prompt)
    parameters = generation_parameters(model, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
    if seed is not None:
        parameters["seed"] = seed
    requested_model = served_model or model
    actual_model, usage = requested_model, None
    content = reasoning = finish_reason = action = error_text = None
    model_mismatch = response_received = response_accepted = False
    raw = ""
    with _session(key) as session:
        LOG.info("请求 SFT 模型 %s，端点 %s，目标 %s，生成参数 %s", requested_model, endpoint, target, parameters)
        start = time.perf_counter()
        try:
            response = session.post(f"{endpoint}/chat/completions", timeout=timeout,
                                    json={"model": requested_model, "messages": messages, **parameters})
        except requests.RequestException as error:
            if model == MODEL_NAME and not strict_response:
                raise
            error_text = _redact(str(error), key)
        finally:
            elapsed = time.perf_counter() - start
        if error_text is None:
            raw = _redact(response.text, key)
            try:
                response.raise_for_status()
                payload = response.json()
                reported_model = payload.get("model")
                actual_model = reported_model or requested_model
                model_mismatch = reported_model != requested_model
                if model_mismatch:
                    raise ValueError(f"请求模型为 {requested_model}，VLM 响应报告 {reported_model!r}")
                usage = payload.get("usage")
                choice = payload["choices"][0]
                finish_reason = choice.get("finish_reason")
                content = choice["message"].get("content")
                response_received = True
                block = (REASONING_BLOCK.match(content)
                         if model == SPATIAL_MODEL and isinstance(content, str) else None)
                if block:
                    reasoning = block[1].strip()
                if finish_reason != "stop" and not (model == MODEL_NAME and finish_reason is None
                                                     and not strict_response):
                    raise ValueError(f"模型没有正常完成，finish_reason={finish_reason!r}")
                response_accepted = True
                answer = content
                if model == SPATIAL_MODEL:
                    tagged_answer = ANSWER_BLOCK.fullmatch(content, block.end()) if block else None
                    if not reasoning or not tagged_answer or re.search(r"</?(?:reasoning|answer)\b", reasoning):
                        raise ValueError("输出须包含非空 reasoning 块及其后的完整 answer 块")
                    answer = tagged_answer[1]
                action = parse_action(answer, pan=pan, tilt=tilt)
            except (ValueError, KeyError, IndexError, TypeError, AttributeError, requests.HTTPError) as error:
                error_text = _redact(str(error), key)
                if backend in ("lan", "cloud") and isinstance(error, requests.HTTPError):
                    try:
                        detail = response.json().get("detail")
                    except (ValueError, AttributeError):
                        detail = None
                    if isinstance(detail, str):
                        error_text += f" ({detail})"
    if model == MODEL_NAME and not strict_response:
        return Inference(actual_model, elapsed, raw, action, error_text, backend, usage)
    return Inference(actual_model, elapsed, raw, action, error_text, backend, usage, diagnostics={
        "content": _redact(content, key) if isinstance(content, str) else None,
        "reasoning": _redact(reasoning, key) if reasoning is not None else None,
        "finish_reason": finish_reason,
        "response_received": response_received,
        "response_accepted": response_accepted,
        "model_mismatch": model_mismatch,
    })
