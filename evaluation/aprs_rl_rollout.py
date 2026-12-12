"""Sample grouped EXP008 trajectories for EXP009 and archive their exact policy inputs."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic

import cv2

from data_builder.aprs_small_fov_rl import OUTPUT as DATASET
from data_builder.aprs_small_fov_test import sha
from data_builder.teacher import lock_directory
from models.client import _connection, _session
from models.inference import MODEL_NAME, Inference, build_messages, generation_parameters, parse_action
from tools.aprs_annotator.session import atomic_write, write_json
from tools.aprs_annotator.small_fov_catalog import ACTION_SPACE, STEP, STOP_THRESHOLD
from tools.aprs_annotator.small_fov_session import SYSTEM, read_json

from .aprs_test import (
    CAMERA,
    CAMERA_METADATA,
    MAX_STEPS,
    MODEL,
    SEED,
    SERVED_MODEL,
    check_adapter,
    episode_results,
    load_panorama,
    save_target_view,
    score_track,
    strict_move,
    verify_model,
    verify_training,
)
from .hos_rollout import GENERATION, run_track, write_page

TEMPLATE = Path(__file__).with_name("aprs_qwen3_vl.jinja")
IMAGE_FIELDS = ("rgb", "egosphere")
RAW_LOGPROBS = "raw_logprobs"
DEFAULT_URL = "http://127.0.0.1:9016/v1"


def model_identity(model, config, endpoint, key, raw_confirmed):
    base = Path(config["model_name_or_path"]).resolve()
    adapter = model / "final_adapter"
    shards = set(read_json(base / "model.safetensors.index.json")["weight_map"].values())
    configs = ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
               "preprocessor_config.json", "generation_config.json")
    with _session(key) as session:
        response = session.get(endpoint.removesuffix("/v1") + "/version", timeout=15)
        response.raise_for_status()
        server_version = response.json()["version"]
    return {
        "served_model": SERVED_MODEL, "base_path": str(base), "adapter_path": str(adapter),
        "base_sha256": {name: sha(base / name) for name in sorted(shards | set(configs))},
        "adapter_sha256": {name: sha(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")},
        "template_sha256": sha(TEMPLATE), "dtype": "bfloat16", "max_model_len": config["cutoff_len"],
        "backend": "vllm", "version": server_version,
        "client_versions": {name: version(name) for name in ("vllm", "torch", "transformers", "tokenizers", "Pillow")},
        "logprobs_mode": RAW_LOGPROBS if raw_confirmed else "unverified",
        "logprobs_mode_source": "operator_verified_server_config" if raw_confirmed else None,
    }


def load_tasks(dataset, task_list, limit):
    manifest = read_json(task_list)
    split, ids = manifest["split"], manifest["task_ids"]
    if (split not in ("train", "val") or not isinstance(ids, list) or not ids
            or any(not isinstance(item, str) for item in ids) or len(ids) != len(set(ids))):
        raise ValueError("任务清单须含有效划分以及非空、不重复的 task_ids")
    metadata = read_json(dataset / "metadata.json")
    paths = (f"tasks/{split}.json", "reward/targets.json")
    if (metadata["camera"] != CAMERA_METADATA or metadata["step_deg"] != STEP
            or metadata["minimum_visibility"] != STOP_THRESHOLD
            or any(sha(dataset / path) != metadata["file_sha256"][path] for path in paths)):
        raise ValueError("RL 数据集相机、可见率阈值或任务文件指纹不符")
    inputs = {item["id"]: item for item in read_json(dataset / paths[0])}
    truth = read_json(dataset / paths[1])
    if any(name not in inputs or name not in truth for name in ids):
        raise ValueError("任务清单含有所选划分之外的任务")
    tasks = {}
    for name in ids[:limit]:
        item, target = inputs[name], truth[name]
        row = target["official"]
        filename = row["Filename"]
        pose = item["initial_pose_deg"]
        relative = item["panorama"]
        if (name != f"train-{target['official_row_index']:06d}" or Path(filename).name != filename
                or relative != f"panoramas/{filename}" or item["description"] != row["Description"]
                or (pose["yaw_deg"], pose["pitch_deg"]) != (row["Pt_Theta"], row["Pt_Phi"])):
            raise ValueError(f"任务输入与官方 Train 标注不符：{name}")
        width, height = row["Img_W"], row["Img_H"]
        tasks[name] = {
            "instruction": item["description"], "initial_pose_deg": [pose["yaw_deg"], pose["pitch_deg"]],
            "category": item["category"], "review_image": relative, "target_view": f"target_views/{name}.png",
            "scene_sha256": metadata["file_sha256"][relative],
            "annotation": {
                "box": [(row["Box_X"] % width) / width, row["Box_Y"] / height,
                        row["Box_W"] / width, row["Box_H"] / height],
                "center": [((row["Box_Theta"] + 180) % 360) / 360, (90 - row["Box_Phi"]) / 180],
            },
        }
    return tasks, {name: truth[name]["official"] for name in tasks}, metadata["dataset_sha256"]


def derived_seed(seed, index):
    data = f"{seed}:{index}".encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big") >> 1


def token_trace(payload, *, require_raw_logprobs=True):
    choice, = payload["choices"]
    prompt, output = payload["prompt_token_ids"], choice["token_ids"]
    usage = payload["usage"]
    if (not prompt or not output or len(prompt) != usage["prompt_tokens"]
            or len(output) != usage["completion_tokens"]
            or any(type(token) is not int or token < 0 for token in prompt + output)):
        raise ValueError("vLLM 的 prompt/output token ID 与计费 token 数不一致")
    if not require_raw_logprobs:
        return choice, prompt, output, None
    records = choice["logprobs"]["content"]
    if len(output) != len(records):
        raise ValueError("vLLM 的生成 token 与 logprob 数量不一致")
    values = []
    for token, record in zip(output, records, strict=True):
        value = record["logprob"]
        if record["token"] != f"token_id:{token}" or not isfinite(value) or not -9999 < value <= 0:
            raise ValueError("vLLM 返回的 token ID 和采样 token 的 logprob 无法对齐")
        values.append(value)
    return choice, prompt, output, values


def request_decision(session, endpoint, generation, timeout, artifacts, archive, seed, raw_confirmed,
                     rgb, ego, instruction, *, pan, tilt):
    index = len(artifacts)
    step_seed = derived_seed(seed, index)
    payload = {
        "model": SERVED_MODEL, "messages": build_messages(rgb, ego, instruction, system_prompt=SYSTEM),
        **generation, "seed": step_seed, "n": 1, "stream": False, "return_token_ids": True,
    }
    if raw_confirmed:
        payload.update(return_tokens_as_token_ids=True, logprobs=True, top_logprobs=0)
    wire = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
    request_name, response_name = f"{index:02d}_request.json.gz", f"{index:02d}_response.json"
    atomic_write(archive / request_name, gzip.compress(wire, mtime=0))
    started = monotonic()
    response = session.post(f"{endpoint}/chat/completions", data=wire, timeout=timeout,
                            headers={"Content-Type": "application/json"})
    elapsed = monotonic() - started
    response.raise_for_status()
    result = response.json()
    if result["model"] != SERVED_MODEL:
        raise ValueError(f"vLLM 返回的策略模型与 EXP008 不符：{result['model']!r}")
    choice, prompt, output, logprobs = token_trace(result, require_raw_logprobs=raw_confirmed)
    atomic_write(archive / response_name, response.content)
    artifacts.append({
        "request_file": request_name, "response_file": response_name, "request_seed": step_seed,
        "prompt_token_ids": prompt, "generated_token_ids": output,
        "old_policy_token_logprobs": logprobs,
    })
    text, reason = choice["message"].get("content"), choice["finish_reason"]
    action, error = None, None
    try:
        if reason != "stop":
            raise ValueError(f"模型没有正常完成，finish_reason={reason!r}")
        action = parse_action(text, pan=pan, tilt=tilt)
    except ValueError as problem:
        error = str(problem)
    return Inference(SERVED_MODEL, elapsed, response.text, action, error, "local", result["usage"],
                     {"content": text, "finish_reason": reason, "response_received": True})


def sample_trajectory(output, task, row, panorama, plan, endpoint, key, timeout, stop, job):
    name, slot = job
    group, identity, folder = trajectory_location(output, job)
    seed = derived_seed(plan["seed"], identity)
    artifacts = []
    folder.parent.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    with TemporaryDirectory(dir=folder.parent, prefix=".collect-") as temporary:
        archive = Path(temporary) / "trajectory"
        archive.mkdir()
        with _session(key) as session:
            def request(rgb, ego, instruction, *, pan, tilt):
                if stop.is_set():
                    raise InterruptedError("采样已停止")
                return strict_move(
                    partial(request_decision, session, endpoint, plan["generation"], timeout, artifacts,
                            archive, seed, plan["policy"]["logprobs_mode"] == RAW_LOGPROBS),
                    rgb, ego, instruction, pan=pan, tilt=tilt,
                )
            policy_task = {field: task[field] for field in ("instruction", "initial_pose_deg")}
            doc = run_track(output, "exp008", name, policy_task, panorama, plan["max_steps"], request,
                            camera=CAMERA, numbered=True, attempt_dir=archive)
        for observation in doc["observations"]:
            for kind in IMAGE_FIELDS:
                observation[kind] = (folder / Path(observation[kind]).name).relative_to(output).as_posix()
        for step, artifact in zip(doc["steps"], artifacts, strict=True):
            step.update(artifact)
        doc.update(group_id=group, trajectory_id=identity, group_slot=slot, trajectory_seed=seed,
                   metrics=score_track(doc, row, True), policy=plan["policy"], generation=plan["generation"],
                   elapsed_seconds=monotonic() - started)
        write_json(archive / "trajectory.json", doc)
        archive.rename(folder)
    return job, doc


def trajectory_location(output, job):
    name, slot = job
    group = f"{name}-g0001"
    identity = f"{group}-t{slot:02d}"
    return group, identity, output / "groups" / group / identity


def publish(output, plan, tasks, completed):
    group_size = plan["group_size"]
    tracks = {f"trajectory-{slot:02d}": {} for slot in range(1, group_size + 1)}
    groups = {}
    for name in tasks:
        records = [doc for (identity, _), doc in completed.items() if identity == name]
        paths = {tuple((item["yaw"], item["pitch"]) for item in doc["observations"]) for doc in records}
        actions = {json.dumps([step["action"] for step in doc["steps"]], sort_keys=True) for doc in records}
        tokens = {tuple(tuple(step["generated_token_ids"]) for step in doc["steps"]) for doc in records}
        groups[name] = {
            "group_id": f"{name}-g0001", "completed": len(records), "planned": group_size,
            "successes": sum(doc["metrics"]["success"] for doc in records),
            "decisions": sum(len(doc["steps"]) for doc in records),
            "unique_pose_sequences": len(paths), "unique_action_sequences": len(actions),
            "unique_token_sequences": len(tokens), "end_reasons": dict(Counter(doc["end_reason"] for doc in records)),
        }
    for job, doc in completed.items():
        _, _, folder = trajectory_location(output, job)
        tracks[f"trajectory-{job[1]:02d}"][job[0]] = {
            "metrics": doc["metrics"], "trajectory_url": (folder / "trajectory.json").relative_to(output).as_posix(),
        }
    report = {"protocol": "aprs_rl_rollout", "groups": groups, "max_steps": plan["max_steps"],
              "policy_logprobs_mode": plan["policy"]["logprobs_mode"]}
    write_json(output / "summary.json", report)
    view = {"tasks": tasks, "tracks": tracks, "report": report,
            "annotations": {name: task["annotation"] for name, task in tasks.items()},
            "cameras": {slot: list(CAMERA[:2]) for slot in tracks}}
    write_page(output, view, "EXP009 · GRPO Rollout 回放")


def run(args):
    dataset, output, model = (path.resolve() for path in (args.dataset, args.output, args.model))
    if any(output.is_relative_to(source) or source.is_relative_to(output) for source in (model, dataset)):
        raise ValueError("采样输出路径须与模型和数据集分离")
    tasks, rows, fingerprint = load_tasks(dataset, args.task_list, args.limit_tasks)
    generation = generation_parameters(MODEL_NAME, max_tokens=GENERATION["max_tokens"],
                                       temperature=args.temperature, top_p=args.top_p)
    config = verify_training(model)
    verify_model(model, config)
    endpoint, key = _connection("local", args.base_url, None)
    check_adapter(endpoint, model, config)
    policy = model_identity(model, config, endpoint, key, args.confirm_raw_logprobs)
    plan = {
        "schema_version": 1, "dataset_sha256": fingerprint, "task_list_sha256": sha(args.task_list),
        "task_ids": list(tasks), "group_size": args.group_size, "max_steps": args.max_steps,
        "seed": args.seed, "generation": generation, "policy": policy, "camera": CAMERA_METADATA,
        "action_space": {"delta_yaw_deg": list(ACTION_SPACE[0]), "delta_pitch_deg": list(ACTION_SPACE[1])},
        "stop_threshold": STOP_THRESHOLD, "endpoint": endpoint,
    }
    stop, started = Event(), monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    with lock_directory(output):
        manifest = output / "run.json"
        if manifest.exists():
            if read_json(manifest) != plan or sha(output / "chat_template.jinja") != policy["template_sha256"]:
                raise ValueError("当前参数、数据或策略已变更，请使用新输出目录")
        else:
            if any(path.name != ".lock" for path in output.iterdir()):
                raise ValueError("输出目录已有文件，请使用新目录")
            atomic_write(output / "chat_template.jinja", TEMPLATE.read_bytes())
            write_json(manifest, plan)

        completed, pending = {}, []
        for name in tasks:
            for slot in range(1, args.group_size + 1):
                job = name, slot
                _, _, folder = trajectory_location(output, job)
                document = folder / "trajectory.json"
                if document.is_file():
                    completed[job] = read_json(document)
                else:
                    pending.append(job)
        pending = pending[:args.max_new_trajectories]
        publish(output, plan, tasks, completed)
        new_count = 0
        try:
            with closing(episode_results(pending, partial(run_job, output, dataset, tasks, rows, plan,
                                                          endpoint, key, args.timeout, stop),
                                         args.concurrency, stop)) as results:
                for job, doc in results:
                    completed[job] = doc
                    new_count += 1
                    print(f"{doc['trajectory_id']} · {doc['end_reason']} · {len(doc['steps'])} 步 · "
                          f"{doc['elapsed_seconds']:.2f}s", flush=True)
        finally:
            # Concurrent trajectories that finished during an interruption are already committed on disk.
            for job in pending:
                _, _, folder = trajectory_location(output, job)
                document = folder / "trajectory.json"
                if job not in completed and document.is_file():
                    completed[job] = read_json(document)
            publish(output, plan, tasks, completed)
            if pending:
                stats = {"started_at": started_at, "elapsed_seconds": monotonic() - started, "concurrency": args.concurrency,
                    "new_trajectories": new_count, "completed_trajectories": len(completed)}
                write_json(output / f"batch-{len(list(output.glob('batch-*.json'))) + 1:04d}.json", stats)
    return completed


def run_job(output, dataset, tasks, rows, plan, endpoint, key, timeout, stop, job):
    name, _ = job
    task, row = tasks[name], rows[name]
    source = dataset / task["review_image"]
    if sha(source) != task["scene_sha256"]:
        raise ValueError(f"RL 全景指纹不符：{name}")
    panorama = load_panorama(output, dataset, row, task["scene_sha256"], retained=True)
    if not (output / task["target_view"]).is_file():
        save_target_view(output, name, panorama, row)
    return sample_trajectory(output, task, row, panorama, plan, endpoint, key, timeout, stop, job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--task-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--base-url", default=DEFAULT_URL)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--limit-tasks", type=int)
    parser.add_argument("--max-new-trajectories", type=int)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--confirm-raw-logprobs", action="store_true",
                        help="已核对服务为 raw_logprobs 时，将对齐的原始概率标为旧策略概率")
    args = parser.parse_args()
    numbers = (args.group_size, args.concurrency, args.limit_tasks, args.max_new_trajectories, args.max_steps)
    if any(value is not None and value < 1 for value in numbers) or not 0 < args.timeout < float("inf"):
        parser.error("数量及超时须为正，且超时须为有限秒数")
    cv2.setNumThreads(1)
    run(args)


if __name__ == "__main__":
    main()
