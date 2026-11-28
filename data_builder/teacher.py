"""Shared sample, request and journal helpers for formal spatial supervision."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import os
import re
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import requests

from configs.paths import ROOT
from models.client import _connection, _image_part, _redact, load_api_key

HUMAN_PREFIX = "Current observation: <image>\nEgoSphere: <image>\nReferring instruction: "


ACTION_ONLY_SUFFIX = "Return exactly one JSON object."


OLD_MOVE_RULE = ('If another turn is needed to search for or align with the target, output '
                 '{"action":"move","delta_theta":8,"delta_phi":6} using relative offsets in degrees.')


MOVE_RULE = ('If another turn is needed to search for or align with the target, output a JSON object with '
             '"action":"move" and numeric "delta_theta" and "delta_phi" fields in degrees.')


OLD_YAW_RULE = "Use the shortest yaw offset and use +180 for a half-turn."


YAW_RULE = "Use a relative yaw offset in (-180, 180] degrees, with +180 for a half-turn."


FIXED_CAMERA = "The camera stays at a fixed physical position and only changes yaw and pitch."


STUDENT_FORMAT = (
    "First write a concise, evidence-based English spatial analysis in <reasoning>...</reasoning>. "
    "Use the current view center as your reference for explored and unexplored space. "
    "Then put exactly one action JSON object in <answer>...</answer>. Output only those two blocks."
)

EGO_LEGEND = (
    """EgoSphere is a 360-degree equirectangular memory of views observed through the current step.
Its center column marks the initial yaw. The blue crosshair marks the current view center. Yaw increases
to the right, and the left and right edges meet on the sphere. Pitch is zero at the equator and increases
upward from -90 degrees at the bottom to +90 at the top. Gray lines mark the 30-degree grid. Orange
arrows show past rotation directions in observation order. Blank black areas generally indicate unexplored
space, although dark observed surfaces may also appear black."""
)


MAX_ATTEMPTS_PER_SAMPLE = 5


@dataclass(frozen=True)
class Sample:
    id: str
    row: dict
    instruction: str
    expert: str
    action: str


def read_samples(path: Path) -> dict[str, Sample]:
    samples = {}
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                human, assistant = row["conversations"]
                expert = assistant["value"]
                action = json.loads(expert)["action"]
                user = human["value"]
                trajectory, step = row["trajectory_id"], row["step"]
                images = row["images"]
                if not (isinstance(trajectory, str) and trajectory and type(step) is int and step >= 0
                        and human["from"] == "human" and assistant["from"] == "gpt"
                        and user.startswith(HUMAN_PREFIX) and user.count("<image>") == 2
                        and user[len(HUMAN_PREFIX):].strip()
                        and action in ("move", "stop") and row["system"].endswith(ACTION_ONLY_SUFFIX)
                        and OLD_MOVE_RULE in row["system"] and OLD_YAW_RULE in row["system"]
                        and isinstance(images, list) and len(images) == 2
                        and all(isinstance(image, str) and image.strip() for image in images)):
                    raise ValueError("unexpected ShareGPT fields")
                sample_id = f"{trajectory}:{step}"
                if sample_id in samples:
                    raise ValueError("duplicate sample ID")
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid training sample at {path}:{line_number}: {error}") from None
            samples[sample_id] = Sample(sample_id, row, user[len(HUMAN_PREFIX):], expert, action)
    return samples


def teacher_request(instruction: str, paths: list[Path], model: str, *,
                    prompt: str, image_bytes: list[bytes]) -> dict:
    content = [{"type": "input_text", "text": prompt}]
    for index, (label, path) in enumerate(zip(("Current RGB observation", "Current EgoSphere memory"), paths)):
        bgr = cv2.imdecode(np.frombuffer(image_bytes[index], dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot decode input image: {path}")
        # Re-encode RGB pixels, dropping any image metadata before uploading.
        picture = _image_part(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        content.extend([
            {"type": "input_text", "text": label},
            {"type": "input_image", "image_url": picture["image_url"]["url"]},
        ])
    content.append({"type": "input_text", "text": f"Referring instruction: {instruction}"})
    return {
        "model": model,
        "input": [{"role": "user", "content": content}],
        "enable_thinking": True,
        "reasoning": {"summary": "auto"},
    }


def final_analysis(payload: dict) -> str:
    if payload["status"] != "completed":
        raise ValueError("Teacher response did not complete")
    # Responses API can return reasoning and other output items alongside assistant messages.
    blocks = [part["text"] for item in payload["output"]
              if item["type"] == "message" and item.get("role") == "assistant"
              and item.get("status", "completed") == "completed"
              for part in item["content"] if part["type"] == "output_text"]
    analysis = "\n".join(blocks).strip()
    if (not analysis or analysis.startswith(("{", "[", "```"))
            or re.search(r"</?(?:reasoning|answer|think|image)\b|<\|", analysis, re.IGNORECASE)):
        raise ValueError("Teacher did not return plain final analysis text")
    return analysis


def action_system(original: str) -> str:
    system = (original.removesuffix(ACTION_ONLY_SUFFIX)
              .replace(OLD_MOVE_RULE, MOVE_RULE)
              .replace(OLD_YAW_RULE, YAW_RULE)
              .replace("past movement directions", "past rotation directions"))
    return f"{FIXED_CAMERA} {system}"


def training_row(sample: Sample, paths: list[Path], analysis: str) -> dict:
    row = sample.row
    human, assistant = row["conversations"]
    return {
        **row,
        "images": [str(path) for path in paths],
        "system": action_system(row["system"]) + STUDENT_FORMAT,
        "conversations": [human, {**assistant, "value": (
            f"<reasoning>\n{analysis}\n</reasoning>\n\n<answer>\n{sample.expert}\n</answer>"
        )}],
    }


def json_line(value) -> str:
    return json.dumps(value, ensure_ascii=False) + "\n"


def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def image_paths(sample: Sample, train_file: Path) -> list[Path]:
    return [train_file.parent / name for name in sample.row["images"]]


def call_teacher(session, endpoint: str, key: str, body: dict, timeout: float, record: dict,
                 *, extract=final_analysis) -> str | None:
    start = perf_counter()
    try:
        response = session.post(f"{endpoint}/responses", json=body, timeout=timeout, allow_redirects=False)
    except requests.RequestException as error:
        record["error"] = f"Teacher request failed: {type(error).__name__}"
        record["retryable"] = isinstance(error, (requests.ConnectionError, requests.Timeout))
        return None
    finally:
        record["elapsed_seconds"] = round(perf_counter() - start, 3)

    status = response.status_code
    record["http_status"] = status
    raw = _redact(response.text, key)
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = None
    else:
        # A provider can echo the credential using JSON Unicode escapes.
        decoded = json.dumps(payload, ensure_ascii=False)
        sanitized = _redact(decoded, key)
        if sanitized != decoded:
            raw = sanitized
            payload = json.loads(raw)
    if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
        record["usage"] = payload["usage"]
    if not 200 <= status < 300:
        record["error"] = f"Teacher returned HTTP {status}"
        record["retryable"] = status in (408, 429) or 500 <= status < 600
        return raw
    try:
        if not isinstance(payload, dict):
            raise ValueError("Teacher returned an invalid JSON response")
        record["model"] = payload.get("model") or record["model"]
        record["analysis"] = extract(payload)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        record["error"] = _redact(f"Invalid teacher output: {error}", key)
        record["retryable"] = True
    return raw


def write_attempt(path: Path, record: dict, raw: str | None) -> None:
    atomic_write(path, json_line({"record": record, "raw": raw}))


def read_attempts(run_dir: Path) -> list[dict]:
    attempts = []
    for path in sorted((run_dir / "attempts").glob("*.json")):
        attempt = json.loads(path.read_text(encoding="utf-8"))
        record = attempt["record"]
        if record["status"] == "in_progress":
            record.update(status="failed", error="Interrupted before a response was saved", retryable=True)
            write_attempt(path, record, None)
        attempts.append(attempt)
    return attempts


def accumulate(usage: Counter, record: dict) -> None:
    """Count provider-reported tokens, including responses with unusable analyses."""
    if record["requested"]:
        usage["requests"] += 1
    stats = record["usage"] or {}
    if not stats:
        if record["requested"]:
            usage["requests_without_usage"] += 1
        return
    usage["responses_with_usage"] += 1
    for field in ("input_tokens", "output_tokens", "total_tokens"):
        value = stats.get(field)
        if type(value) is int and value >= 0:
            usage[field] += value
    details = stats.get("output_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if type(reasoning) is int and reasoning >= 0:
        usage["reasoning_tokens"] += reasoning


def save_raw(run_dir: Path, attempt: dict) -> None:
    raw = attempt["raw"]
    if raw is not None:
        path = run_dir / attempt["record"]["raw_response"]
        if not path.is_file():
            atomic_write(path, raw)


@contextmanager
def lock_directory(run_dir: Path):
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another generator is already writing to this --dataset-dir") from None
        yield


def remote_connection(config: Path | None, base_url: str | None) -> tuple[str, str]:
    fallback = ROOT / "configs/actor.local.json"
    if config is None and not os.getenv("DASHSCOPE_API_KEY", "").strip() and fallback.is_file():
        config = fallback
    return _connection("remote", base_url, load_api_key(config, "remote"))
