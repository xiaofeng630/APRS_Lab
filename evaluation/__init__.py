"""Shared model selection, inference settings and result storage."""

import json
import math
import os
import re
from argparse import ArgumentTypeError
from datetime import datetime, timezone
from hashlib import sha256
from uuid import uuid4

from configs.paths import ROOT

OUTPUT = ROOT / "outputs/evaluation"
MODELS = {"base": "Qwen3-VL-2B-Instruct", "base4b": "Qwen3-VL-4B-Instruct", "exp001": "aprs-exp001",
          "exp002": "aprs-exp002", "exp003": "aprs-exp003", "exp006": "aprs-exp006",
          "exp007": "aprs-exp007"}
CHAT_TEMPLATE = ROOT / "evaluation/aprs_qwen3_vl.jinja"
SCHEMA_VERSION = 1


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise ArgumentTypeError("必须为正整数")
    return value


def add_model_args(parser):
    parser.add_argument("--model", required=True, help=f"{'、'.join(MODELS)} 或自定义标识")
    parser.add_argument("--served-model", help="服务 /models 公布的精确名称")
    parser.add_argument("--base-url", help="OpenAI API 地址，含 /v1")
    parser.add_argument("--backend", choices=("local", "remote"), default="local")
    parser.add_argument("--model-revision", help="部署的权重版本或校验值，写入运行记录")
    parser.add_argument("--max-tokens", type=positive_int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120.0)


def model_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value) or value == "comparisons":
        raise ValueError(f"无效的评估模型标识：{value!r}")
    return value


def inference_settings(args):
    from models.client import _connection
    from models.inference import (IMAGE_MAX_PIXELS, IMAGE_MIN_PIXELS, MODEL_NAME, SYSTEM_PROMPT,
                                  generation_parameters)

    model_id(args.model)
    served = args.served_model if args.served_model is not None else MODELS.get(args.model)
    if not served or not served.strip():
        raise ValueError("自定义模型须通过 --served-model 指定精确的服务模型名")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("--timeout 必须为正的有限秒数")
    endpoint, key = _connection(args.backend, args.base_url, os.getenv("APRS_EVAL_API_KEY"))
    generation = generation_parameters(MODEL_NAME, max_tokens=args.max_tokens,
                                       temperature=args.temperature, top_p=args.top_p)
    config = {
        "generation": generation,
        "timeout_seconds": args.timeout,
        "system_sha256": sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "chat_template": "aprs_qwen3_vl",
        "chat_template_sha256": sha256(CHAT_TEMPLATE.read_bytes()).hexdigest(),
        "images": ["rgb", "egosphere"],
        "image_min_pixels": IMAGE_MIN_PIXELS,
        "image_max_pixels": IMAGE_MAX_PIXELS,
    }
    connection = {"base_url": endpoint, "backend": args.backend, "served_model": served, "api_key": key}
    return config, connection


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def new_run_dir(parent):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = parent / f"{stamp}-{uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def new_run(args, mode, config, connection, output):
    directory = new_run_dir(output / args.model / mode)
    record = {
        "schema_version": SCHEMA_VERSION, "run_id": directory.name, "mode": mode, "model": args.model,
        "served_model": connection["served_model"], "base_url": connection["base_url"],
        "backend": connection["backend"], "model_revision": args.model_revision,
        "started_at": utc_now(), "status": "running", "evaluation_config": config,
    }
    write_json(directory / "summary.json", record)
    print(f"评估目录 {directory}，模型 {record['served_model']} @ {record['base_url']}", flush=True)
    return directory, record


def finish_run(directory, record, **fields):
    record.update(finished_at=utc_now(), **fields)
    write_json(directory / "summary.json", record)


def error_info(error, key):
    from models.client import _redact

    return {"type": type(error).__name__, "message": _redact(str(error), key)}
