"""手动验证阿里云百炼 Token Plan 的文本流式接口。"""

import sys
import warnings
from getpass import GetPassWarning, getpass
from time import perf_counter


def main() -> int:
    from httpx import HTTPError
    from openai import APIError, DefaultHttpxClient, OpenAI

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)
            api_key = getpass("请输入 Token Plan API Key：").strip()
    except (EOFError, GetPassWarning):
        print("请在支持隐藏输入的终端中运行。", file=sys.stderr)
        return 1
    if not api_key:
        print("API Key 不能为空。", file=sys.stderr)
        return 1

    first_token_at = None
    output_section = None
    usage = None
    with OpenAI(
        base_url="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        api_key=api_key,
        max_retries=0,
        # 与项目现有的远程模型客户端一样直连，忽略环境代理。
        http_client=DefaultHttpxClient(follow_redirects=False, trust_env=False),
    ) as client:
        started_at = perf_counter()
        try:
            with client.chat.completions.create(
                model="qwen4-max",
                messages=[{"role": "user", "content": "请简单介绍一下你自己。"}],
                stream=True,
                stream_options={"include_usage": True},
            ) as stream:
                for chunk in stream:
                    if chunk.usage is not None:
                        usage = chunk.usage
                    if not chunk.choices:
                        continue

                    delta = chunk.choices[0].delta
                    if delta is None:
                        continue
                    for section, fragment in (
                        ("推理内容", getattr(delta, "reasoning_content", None)),
                        ("最终回答", delta.content),
                    ):
                        if not fragment:
                            continue
                        if first_token_at is None:
                            first_token_at = perf_counter()
                        if output_section != section:
                            print(f"\n{section}：", flush=True)
                            output_section = section
                        print(fragment, end="", flush=True)
        except (APIError, HTTPError) as exc:
            details = str(exc)
            if exc.__cause__ is not None:
                details += f"（{exc.__cause__}）"
            details = details.replace(api_key, "[已隐藏]")
            print(f"\n请求失败（{type(exc).__name__}）：{details}", file=sys.stderr)
            return 1
        finally:
            elapsed = perf_counter() - started_at
            print()
            if first_token_at is None:
                print("首 Token 响应耗时：未收到文本")
            else:
                print(f"首 Token 响应耗时：{first_token_at - started_at:.3f} 秒")
            print(f"总请求耗时：{elapsed:.3f} 秒")
            if usage is not None:
                print(f"Token 消耗：{usage.model_dump_json(exclude_none=True)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
