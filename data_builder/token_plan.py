"""Token Plan Chat Completions transport for APRS teacher trajectories."""

from getpass import GetPassWarning, getpass
from time import perf_counter
import warnings

from models.client import _redact
from .teacher import json_line

BASE_URL = "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
MODEL = "qwen4-max"


def prompt_key():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)
            key = getpass("请输入 Token Plan API Key：").strip()
    except (EOFError, GetPassWarning):
        raise ValueError("请在支持隐藏输入的终端中运行。") from None
    if not key:
        raise ValueError("API Key 不能为空。")
    return key


def token_plan_client(key, timeout):
    from openai import DefaultHttpxClient, OpenAI

    return OpenAI(base_url=BASE_URL, api_key=key, max_retries=0, timeout=timeout,
                  http_client=DefaultHttpxClient(follow_redirects=False, trust_env=False))


def error_kind(detail, status, error):
    words = "".join(character for character in detail.lower() if character.isalnum())
    if status == 402 or any(term in words for term in (
        "insufficientbalance", "insufficientquota", "balanceinsufficient", "quotaexceeded",
        "quotaexhausted", "arrearage", "overdue", "freequota", "insufficientcredit", "creditexhausted",
        "creditsexhausted", "creditsdepleted", "余额不足", "欠费", "额度耗尽", "额度不足", "用量已达上限",
    )):
        return "quota"
    if status == 429:
        return "rate_limited"
    if status == 408 or type(error).__name__.endswith(("Timeout", "TimeoutError")):
        return "timeout"
    if status in (401, 403, 404):
        return "service_rejected"
    return "response_error"


def stream_step(client, label, body, key):
    # 转换消息格式，保留正式闭环生成的提示词、双图字节和排列顺序。
    prompt, *images = body["input"][0]["content"]
    content = [{"type": "text", "text": prompt["text"]}]
    content.extend({"type": "image_url", "image_url": {"url": image["image_url"]}} for image in images)
    parts = {"reasoning_content": [], "final_answer": []}
    record = {"model": body["model"], "requested": True, "usage": None, "error": None,
              "first_token_seconds": None, "finish_reason": None}
    usage_payload = None
    provider_error = None
    section = None
    started_at = perf_counter()
    try:
        with client.chat.completions.create(
            model=body["model"], messages=[{"role": "user", "content": content}],
            stream=True, stream_options={"include_usage": True},
            extra_body={"enable_thinking": body["enable_thinking"]},
        ) as stream:
            record["http_status"] = 200
            for chunk in stream:
                if chunk.model:
                    record["model"] = chunk.model
                    record["response_model"] = chunk.model
                if chunk.usage is not None:
                    usage = chunk.usage
                    usage_payload = usage.model_dump(exclude_none=True)
                    record["usage"] = {
                        "input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens,
                        "output_tokens_details": {"reasoning_tokens": getattr(
                            usage.completion_tokens_details, "reasoning_tokens", None)},
                        "total_tokens": usage.total_tokens,
                    }
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason is not None:
                    record["finish_reason"] = choice.finish_reason
                delta = choice.delta
                if delta is None:
                    continue
                for field, fragment in (("reasoning_content", getattr(delta, "reasoning_content", None)),
                                        ("final_answer", delta.content)):
                    if not fragment:
                        continue
                    if record["first_token_seconds"] is None:
                        record["first_token_seconds"] = round(perf_counter() - started_at, 3)
                    parts[field].append(fragment)
                    if section != field:
                        heading = "推理内容" if field == "reasoning_content" else "最终回答"
                        print(f"\n{label} {heading}", flush=True)
                        section = field
                    print(_redact(fragment, key), end="", flush=True)
        if record["finish_reason"] != "stop" or not parts["final_answer"]:
            raise ValueError(f"流式回答未正常完成，finish_reason={record['finish_reason']!r}")
    except KeyboardInterrupt:
        record.update(error="用户中断流式请求", kind="interrupted")
    except Exception as error:
        detail = f"{type(error).__name__}: {error}"
        if error.__cause__ is not None:
            detail += f" ({error.__cause__})"
        record["error"] = _redact(detail, key)
        status = getattr(error, "status_code", None) or record.get("http_status")
        payload = getattr(error, "body", None)
        if isinstance(payload, dict):
            payload = payload.get("error", payload)
        if isinstance(payload, dict):
            provider_error = {field: _redact(str(payload[field]), key)
                              for field in ("code", "message", "type") if payload.get(field) is not None}
        record.update(http_status=status, kind=error_kind(f"{detail} {provider_error}", status, error))
        if provider_error:
            record["provider_error"] = provider_error
    record["elapsed_seconds"] = round(perf_counter() - started_at, 3)
    record.update({field: _redact("".join(fragments), key) for field, fragments in parts.items()})
    print(f"\n{label} 首 Token {record['first_token_seconds']} 秒，"
          f"总耗时 {record['elapsed_seconds']} 秒，Token 用量 {record['usage']}", flush=True)
    if not record["error"]:
        record["analysis"] = record["final_answer"]
    raw = {
        "model": record["model"], "usage": usage_payload,
        "choices": [{"message": {"role": "assistant", "content": record["final_answer"],
                                 "reasoning_content": record["reasoning_content"]},
                     "finish_reason": record["finish_reason"]}],
    }
    if record["error"]:
        raw["error"] = provider_error or {"message": record["error"]}
    return record, json_line(raw)
