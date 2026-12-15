"""Sequential, monitored closed-loop concurrency sweep against one fixed server."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from configs.paths import ROOT

LEVELS = (2, 4, 6, 8, 10)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def http(path):
    with build_opener(ProxyHandler({})).open(
        "http://127.0.0.1:9016" + path, timeout=5
    ) as response:
        return response.read().decode()


def metric(text, name):
    return sum(
        float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith((name + "{", name + " "))
    )


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def summarize(directory, seconds, returncode, telemetry):
    plan = (
        read(directory / "manifest.json")
        if (directory / "manifest.json").exists()
        else {}
    )
    report = (
        read(directory / "summary.json")
        if (directory / "summary.json").exists()
        else {}
    )
    paths = sorted(directory.glob("*/*/trajectory.json"))
    docs = [read(p) for p in paths]
    committed = {d["task_id"] for d in docs}
    # Failed final attempts also consume time/tokens, and must enter throughput accounting.
    for failure in report.get("failed_tasks", {}).values():
        if failure.get("trajectory_url"):
            p = directory / failure["trajectory_url"]
            if p.exists() and (doc := read(p)).get("task_id") not in committed:
                docs.append(doc)
    steps = [s for d in docs for s in d["steps"]]
    latencies = [s["inference_seconds"] for s in steps]
    completion_tokens = sum(
        (s.get("usage") or {}).get("completion_tokens", 0) or 0 for s in steps
    )
    prompt_tokens = sum(
        (s.get("usage") or {}).get("prompt_tokens", 0) or 0 for s in steps
    )
    retries = sum(len(s.get("api_attempts", [])) for s in steps)
    samples = []
    if telemetry.exists():
        with telemetry.open() as stream:
            samples = list(csv.DictReader(stream))

    def values(key):
        return [float(row[key]) for row in samples if row.get(key) not in (None, "")]

    gpu, memory, cpu = (
        values("gpu_util_percent"),
        values("gpu_memory_used_mib"),
        values("cpu_percent"),
    )
    return {
        "concurrency": plan.get("concurrency"),
        "returncode": returncode,
        "complete": report.get("complete", False),
        "completed_tasks": len(committed),
        "failed_tasks": len(report.get("failed_tasks", {})),
        "decisions": len(steps),
        "wall_seconds": seconds,
        "tasks_per_second": len(committed) / seconds,
        "decisions_per_second": len(steps) / seconds,
        "completion_tokens": completion_tokens,
        "completion_tokens_per_second": completion_tokens / seconds,
        "prompt_tokens": prompt_tokens,
        "request_mean_seconds": statistics.mean(latencies) if latencies else None,
        "request_p50_seconds": percentile(latencies, 0.5),
        "request_p95_seconds": percentile(latencies, 0.95),
        "api_retry_records": retries,
        "successes": sum(d.get("metrics", {}).get("success", False) for d in docs),
        "gpu_memory_peak_mib": max(memory) if memory else None,
        "gpu_util_mean_percent": statistics.mean(gpu) if gpu else None,
        "gpu_util_p95_percent": percentile(gpu, 0.95),
        "gpu_util_peak_percent": max(gpu) if gpu else None,
        "cpu_mean_percent": statistics.mean(cpu) if cpu else None,
        "max_server_running_requests": max(values("server_running") or [0]),
        "max_server_waiting_requests": max(values("server_waiting") or [0]),
        "directory": str(directory),
    }


class Monitor:
    def __init__(self, path):
        self.path, self.stop = path, threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        import psutil

        psutil.cpu_percent()
        with self.path.open("w", newline="") as stream:
            fields = [
                "timestamp",
                "gpu_memory_used_mib",
                "gpu_util_percent",
                "gpu_temperature_c",
                "gpu_power_w",
                "cpu_percent",
                "server_running",
                "server_waiting",
                "error",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            while not self.stop.is_set():
                row = {"timestamp": datetime.now().astimezone().isoformat()}
                try:
                    raw = (
                        subprocess.check_output(
                            [
                                "nvidia-smi",
                                "--id=0",
                                "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
                                "--format=csv,noheader,nounits",
                            ],
                            text=True,
                            timeout=4,
                        )
                        .strip()
                        .split(",")
                    )
                    row.update(zip(fields[1:5], (x.strip() for x in raw), strict=True))
                    row["cpu_percent"] = psutil.cpu_percent()
                    metrics = http("/metrics")
                    row["server_running"] = metric(metrics, "vllm:num_requests_running")
                    row["server_waiting"] = metric(metrics, "vllm:num_requests_waiting")
                except (
                    OSError,
                    ValueError,
                    TimeoutError,
                    subprocess.SubprocessError,
                ) as error:
                    row["error"] = str(error)
                writer.writerow(row)
                stream.flush()
                self.stop.wait(1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=12)


def phase(root, name, concurrency, task_list, experiment):
    directory = root / name
    # Never resume a timed phase: skipped work would invalidate its throughput denominator.
    if directory.exists():
        raise FileExistsError(directory)
    before = http("/metrics")
    (root / f"{name}_metrics_before.txt").write_text(before)
    environment = {
        **os.environ,
        "APRS_CONCURRENCY": str(concurrency),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    command = [
        "bash",
        str(ROOT / "tools/aprs_test400.sh"),
        "evaluate",
        experiment,
        "--task-list",
        str(task_list),
        "--output",
        str(directory),
    ]
    write(
        root / f"{name}_command.json",
        {"command": command, "APRS_CONCURRENCY": concurrency},
    )
    started = time.perf_counter()
    with (
        Monitor(root / f"{name}_gpu.csv"),
        (root / f"{name}_client.log").open("w") as log,
    ):
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f"[{name}] {line}", end="", flush=True)
            returncode = process.wait()
            process.stdout.close()
        except BaseException:
            process.terminate()
            process.wait(timeout=15)
            raise
        seconds = time.perf_counter() - started
    try:
        after = http("/metrics")
    except OSError as error:
        after = f"# unavailable: {error}"
    (root / f"{name}_metrics_after.txt").write_text(after)
    result = summarize(directory, seconds, returncode, root / f"{name}_gpu.csv")
    for key in (
        "vllm:num_preemptions_total",
        "vllm:request_success_total",
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
    ):
        result[key] = metric(after, key) - metric(before, key)
    write(root / f"{name}_result.json", result)
    return result


def publish(root, results):
    write(root / "results.json", results)
    if results:
        with (root / "results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    good = [r for r in results if r["complete"] and r["returncode"] == 0]
    best = max(good, key=lambda r: r["decisions_per_second"], default=None)
    knee = (
        min(
            (
                r
                for r in good
                if r["decisions_per_second"] >= best["decisions_per_second"] * 0.95
            ),
            key=lambda r: r["concurrency"],
            default=None,
        )
        if best
        else None
    )
    write(
        root / "recommendation.json",
        {
            "best_observed_decision_throughput_concurrency": best["concurrency"]
            if best
            else None,
            "lowest_concurrency_within_5pct_of_best": knee["concurrency"]
            if knee
            else None,
            "interpretation": "Observed closed-loop throughput, not a proven hardware maximum; 20 tasks have tail effects and batch-dependent paths.",
        },
    )
    lines = [
        "# EXP008 并发梯度测速",
        "",
        "同一服务 max_num_seqs=10，显存预算0.82。固定同20条任务，预热后依次2/4/6/8/10。",
        "计时为客户端进程完整墙钟时间，包含CPU投影、编码、文件检查与汇总。请求延迟为原 inference_seconds，包含HTTP请求及服务队列，不含客户端图像生成。",
        "GPU整卡采样包含桌面显存；使用1秒采样估算峰值，短暂峰值可能漏采。指标原文、服务日志及逐秒采样单独保存。",
        "",
    ]
    for r in results:
        lines.append(
            f"- 并发{r['concurrency']}：{r['completed_tasks']}/20任务，{r['decisions']}决策，"
            f"{r['wall_seconds']:.2f}s，{r['decisions_per_second']:.3f}决策/s，"
            f"{r['completion_tokens_per_second']:.2f}输出token/s；P95请求{r['request_p95_seconds']}s；"
            f"显存峰值{r['gpu_memory_peak_mib']}MiB；GPU均值{r['gpu_util_mean_percent']}%；失败{r['failed_tasks']}。"
        )
    lines += [
        "",
        "## 判读限制",
        "吞吐接近最大值的最小并发可作运行折中；单请求延迟上升不代表吞吐下降。固定服务上限10的试验不能证明更高服务上限下GPU不再有提升。",
        "同任务闭环的动作、决策数量和token长度可能随批处理改变，所以同时比较任务吞吐、决策吞吐、token吞吐和成功数；不能将20条成功率差异解释为并发对模型能力的因果影响。",
        "20个任务在并发10时只有约两波，长轨迹尾部会降低平均利用率；此测试确定候选档位，不保证全量长任务的最优值。",
        "每档输出为独立目录，历史probe及正式结果均未修改；没有更改数据集、图像预算、精度和软件环境。",
    ]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--experiment", choices=["EXP008", "EXP011", "EXP012"], default="EXP008"
    )
    parser.add_argument(
        "--task-list",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    frozen_tasks = Path("/home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV_400/subsets/all_400.json")
    root = args.output.resolve()
    source = args.task_list.resolve() if args.task_list else frozen_tasks
    root.mkdir(parents=True, exist_ok=True)
    if (root / "sweep_plan.json").exists():
        raise FileExistsError(
            "Use a new sweep directory; timed results cannot be resumed"
        )
    names = read(source) if args.task_list else read(source)[:20]
    all_names = read(
        Path("/home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV_400/subsets/all_400.json")
    )
    if names != all_names[:20] or len(set(names)) != 20:
        raise ValueError("Expected the original frozen 20-task prefix")
    models = json.loads(http("/v1/models"))
    alias = f"aprs-{args.experiment.lower()}"
    served = next(m for m in models["data"] if m["id"] == alias)
    expected = (
        ROOT / f"outputs/deployment/Test400_models/{args.experiment}/final_adapter"
    )
    if Path(served["root"]).resolve() != expected.resolve():
        raise ValueError("Service adapter differs from requested experiment")
    command = subprocess.check_output(["pgrep", "-af", "vllm serve"], text=True)
    if not any(
        "--max-num-seqs 10" in line and "--port 9016" in line
        for line in command.splitlines()
    ):
        raise ValueError("Port 9016 service must use --max-num-seqs 10")
    write(
        root / "sweep_plan.json",
        {
            "levels": LEVELS,
            "server_max_num_seqs": 10,
            "source_task_list": str(source),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "task_ids": names,
            "server_models": models,
            "server_command": command,
            "gpu_memory_utilization": 0.82,
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
            ).strip(),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "git_diff_sha256": hashlib.sha256(
                subprocess.check_output(["git", "diff"], cwd=ROOT)
            ).hexdigest(),
            "started_at": datetime.now().astimezone().isoformat(),
            "warmup_tasks": 2,
        },
    )
    write(root / "tasks20.json", names)
    write(root / "warmup_tasks.json", names[:2])
    warmup = phase(root, "warmup", 2, root / "warmup_tasks.json", args.experiment)
    write(root / "warmup_result.json", warmup)
    if not warmup["complete"]:
        publish(root, [])
        raise RuntimeError("Warmup failed; no timed phases started")
    results = []
    for level in LEVELS:
        print(f"START concurrency={level}", flush=True)
        result = phase(root, f"c{level}", level, root / "tasks20.json", args.experiment)
        results.append(result)
        publish(root, results)
        print("PHASE_RESULT " + json.dumps(result, ensure_ascii=False), flush=True)
        if result["returncode"] or not result["complete"]:
            print("STOP: incomplete phase; preserving diagnostics", flush=True)
            break
    print("SWEEP_REPORT " + str(root / "REPORT.md"), flush=True)


if __name__ == "__main__":
    main()
