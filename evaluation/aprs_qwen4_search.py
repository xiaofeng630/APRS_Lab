"""Run five paired Qwen4-Max and published-human SmallFOV searches on clean Train."""

import argparse
import csv
import os
import re
from dataclasses import replace
from functools import partial
from io import StringIO
from pathlib import Path
from random import Random
from shutil import copyfile
from time import monotonic

from openai import APIError

from camera.hikvision import pan_delta
from configs.paths import ROOT
from data_builder.hos_fov_pilot import file_hash
from data_builder.teacher import lock_directory
from data_builder.token_plan import BASE_URL, MODEL, token_plan_client
from models.client import _redact, load_api_key
from models.inference import IMAGE_MAX_PIXELS, IMAGE_MIN_PIXELS, Inference, build_messages, parse_action
from tools.aprs_annotator.geometry import ERP_SIZE
from tools.aprs_annotator.session import atomic_write, write_json
from tools.aprs_annotator.small_fov_catalog import CAMERA as CAMERA_METADATA
from tools.aprs_annotator.small_fov_catalog import FINE_STEP, STOP_THRESHOLD, action_space
from tools.aprs_annotator.small_fov_session import read_json

from .aprs_test import CAMERA, MAX_STEPS, SEED, load_panorama, official_metrics, score_track, summarize
from .hos_rollout import run_track, write_page
from .replay_frames import Frames

DATASET = Path("/home/xiaofeng/datasets/APRS/aprs_sft_train_v1_v4_2026-12-18/APRS_SFT_SmallFOV")
OUTPUT = ROOT / "outputs/evaluation/aprs-qwen4-search/train5-seed42"
GENERATION = {"temperature": 0, "max_tokens": 1024, "extra_body": {"enable_thinking": False}}
FIELDS = ("scene", "clues", "hypothesis", "rationale")
REPLY = re.compile(
    r"\s*<reasoning>\s*"
    + "".join(rf"<{field}>(.+?)</{field}>\s*" for field in FIELDS)
    + r"</reasoning>\s*<answer>(.+?)</answer>\s*", re.S
)
PROMPT = """Search for the described object with a camera (horizontal FOV 52.76°, vertical FOV 31.18°).
The first image is current RGB. The second is the EgoSphere built from observed views, including the
current view. Its center longitude is the initial heading. Numbers mark visits and the red cross marks
the current heading. The unobserved background is black. Use the actual camera view to verify the
described object and its spatial relations. If you can verify the target and judge that at least 80%
of it is in the current view, STOP. Otherwise MOVE to investigate or improve framing. Positive yaw
turns right and positive pitch turns up. Both relative angles must be integer multiples of 5 degrees.
Use a yaw from -175 to +180 and keep camera pitch within [-90, 90].

Output exactly this format. Replace each placeholder with your own concise search analysis.
<reasoning>
<scene>Interpret the current scene.</scene>
<clues>Identify observations that bear on the description.</clues>
<hypothesis>Estimate the target location or state what is still uncertain.</hypothesis>
<rationale>Explain the specific action you chose.</rationale>
</reasoning>
<answer>{"action":"move","delta_theta":20,"delta_phi":-5}</answer>
For STOP use <answer>{"action":"stop"}</answer>. Output a single action, with no Markdown fence."""


def select_tasks(dataset):
    catalog = read_json(dataset / "tasks/train.json")
    config = catalog["configuration"]
    if config["camera"] != CAMERA_METADATA or config["stop_visible_fraction"] != STOP_THRESHOLD:
        raise ValueError("人工标注的相机或成功阈值与闭环评分协议不一致")
    rows = {entry["id"]: entry for entry in catalog["tasks"] if entry["eligibility"] == "candidate"}
    published = {}
    for path in sorted((dataset / "tasks").glob("train-*/trajectory.json")):
        record = read_json(path)
        name = path.parent.name
        track = record["published"]
        if name in rows and track and track["status"] == "completed":
            if record["task_id"] != name or record["panorama"] != f"panoramas/{rows[name]['official']['Filename']}":
                raise ValueError(f"人工轨迹来源不匹配：{name}")
            published[name] = (path, track)
    selected = Random(SEED).sample(sorted(published), 5)
    return config, len(published), {name: (rows[name], *published[name]) for name in selected}


def infer(client, key, rgb, ego, instruction, *, pan, tilt):
    messages = build_messages(rgb, ego, instruction, system_prompt=PROMPT)
    started = monotonic()
    try:
        reply = client.chat.completions.create(model=MODEL, messages=messages, **GENERATION)
    except (APIError, KeyboardInterrupt) as error:
        status = getattr(error, "status_code", None)
        detail = _redact(str(error), key)
        if isinstance(error, KeyboardInterrupt):
            detail = "用户中断请求"
        return Inference(MODEL, monotonic() - started, detail, None,
                         f"{type(error).__name__}: {detail}", "token_plan", None,
                         {"http_status": status, "interrupted": isinstance(error, KeyboardInterrupt)})
    elapsed = monotonic() - started
    usage = reply.usage.model_dump(mode="json", exclude_none=True) if reply.usage else None
    raw = _redact(reply.model_dump_json(), key)
    if reply.model != MODEL or len(reply.choices) != 1:
        return Inference(reply.model, elapsed, raw, None, "响应模型或候选数与请求不一致",
                         "token_plan", usage, {"response_received": True, "model_mismatch": True})
    choice = reply.choices[0]
    content = _redact(choice.message.content or "", key)
    diagnostics = {"response_received": True, "content": content, "finish_reason": choice.finish_reason}
    action, error = None, None
    try:
        match = REPLY.fullmatch(content)
        if choice.finish_reason != "stop" or not match or not all(part.strip() for part in match.groups()):
            raise ValueError("回复缺少完整的四项搜索分析或末尾动作")
        diagnostics["search_analysis"] = dict(zip(FIELDS, (part.strip() for part in match.groups()[:-1]), strict=True))
        parsed = parse_action(match[5], pan=pan, tilt=tilt)
        diagnostics["parsed_action"] = {"action": parsed.action, "delta_theta": parsed.delta_theta,
                                        "delta_phi": parsed.delta_phi}
        yaw_grid, pitch_grid = action_space(FINE_STEP)
        if parsed.delta_theta not in yaw_grid or parsed.delta_phi not in pitch_grid:
            raise ValueError(f"MOVE 必须落在 {FINE_STEP}° 动作格点上")
        action = replace(parsed, target_pan=pan_delta(parsed.target_pan, 0))
    except ValueError as problem:
        error = str(problem)
    print(f"  {elapsed:.1f}s · {action or error}", flush=True)
    return Inference(reply.model, elapsed, raw, action, error, "token_plan", usage, diagnostics)


def human_track(output, dataset, name, published, panorama, row, task):
    frames = published["frames"]
    observations, steps = [], []
    def position(frame):
        return [frame["pose"]["yaw_deg"], frame["pose"]["pitch_deg"]]

    if position(frames[0]) != task["initial_pose_deg"] or frames[-1]["action"] != {"action": "stop"}:
        raise ValueError(f"人工轨迹起点或 STOP 无法与模型轨迹配对：{name}")
    camera = Frames(panorama, CAMERA, ERP_SIZE, numbered=True)
    folder = output / "human" / name
    folder.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        yaw, pitch = position(frame)
        _, _, obs = camera.capture(yaw, pitch)
        for kind in ("rgb", "egosphere"):
            path = folder / f"{i:02d}_{kind}.png"
            copyfile(dataset / frame["images"][kind], path)
            obs[kind] = path.relative_to(output).as_posix()
        observations.append(obs)
        after = min(i + 1, len(frames) - 1)
        action = frame["action"]
        steps.append({"observation_index": i, "result_observation_index": after, "action": action,
                      "parsed_action": action, "executed_action": action, "pose_before_deg": [yaw, pitch],
                      "pose_after_deg": position(frames[after]), "inference_seconds": 0,
                      "search_intent": frame.get("search_intent")})
    doc = {"task_id": name, "task": task, "observations": observations, "steps": steps,
           "end_reason": "model_stop", "assisted": published["assisted"]}
    doc["metrics"] = score_track(doc, row, True)
    doc["metrics"]["inference_seconds"] = None
    if not doc["metrics"]["success"]:
        raise ValueError(f"人工发布轨迹未通过现行评分：{name}")
    write_json(folder / "trajectory.json", doc)
    return doc


def publish(output, tasks, tracks):
    scored = {label: {name: doc for name, doc in group.items() if doc["end_reason"] != "api_error"}
              for label, group in tracks.items()}
    summaries = {label: summarize(group, len(tasks)) for label, group in scored.items()}
    results = {label: {name: doc["metrics"] for name, doc in group.items()} for label, group in tracks.items()}
    paired = {name: {"qwen4-max": results[MODEL].get(name), "human": results["human"][name]} for name in tasks}
    for name, pair in paired.items():
        model, human = pair[MODEL], pair["human"]
        pair["delta_model_minus_human"] = {
            metric: value - human[metric]
            for metric, value in model.items()
            if type(value) in (int, float) and type(human[metric]) in (int, float)
            and metric != "inference_seconds"
        } if name in scored[MODEL] else None
    report = {"protocol": "aprs_search", "max_steps": MAX_STEPS, "official_metrics": official_metrics(),
              "track_labels": {MODEL: "Qwen4-Max · 5°", "human": "人工 · 归档轨迹"},
              "summaries": summaries, "results": results,
              "paired": paired, "complete": len(scored[MODEL]) == len(tasks),
              "api_errors": [name for name in tracks[MODEL] if name not in scored[MODEL]]}
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    keys = list(summaries[MODEL])
    writer.writerow(["track", *keys])
    for label, metrics in summaries.items():
        writer.writerow([label, *(metrics[key] for key in keys)])
    atomic_write(output / "summary.csv", stream.getvalue().encode())
    write_json(output / "summary.json", report)
    write_page(output, {"tasks": tasks, "tracks": tracks, "report": report,
                        "annotations": {name: task["annotation"] for name, task in tasks.items()},
                        "cameras": dict.fromkeys(tracks, CAMERA)}, "Qwen4-Max 与人工 SmallFOV 搜索回放")
    return report


def run(dataset, output, credentials, *, prepare_only=False):
    if output.is_relative_to(dataset) or dataset.is_relative_to(output):
        raise ValueError("实验输出与原数据必须位于独立目录")
    config, population, selected = select_tasks(dataset)
    tasks = {}
    for name, (entry, path, track) in selected.items():
        row = entry["official"]
        panorama = f"panoramas/{row['Filename']}"
        sha = file_hash(dataset / panorama)
        w, h = row["Img_W"], row["Img_H"]
        tasks[name] = {"instruction": row["Description"], "category": row["Category"],
                       "initial_pose_deg": [row["Pt_Theta"], row["Pt_Phi"]], "official": row,
                       "review_image": panorama, "panorama_sha256": sha,
                       "human_trajectory_sha256": file_hash(path), "human_assisted": track["assisted"],
                       "annotation": {"box": [row["Box_X"] % w / w, row["Box_Y"] / h,
                                              row["Box_W"] / w, row["Box_H"] / h]}}
    plan = {"dataset": str(dataset), "catalog_sha256": file_hash(dataset / "tasks/train.json"),
            "seed": SEED, "population": population, "task_ids": list(tasks), "tasks": tasks,
            "model": MODEL, "endpoint": BASE_URL, "generation": GENERATION, "system_prompt": PROMPT,
            "image_budget": [IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS], "camera": CAMERA_METADATA,
            "max_steps": MAX_STEPS, "stop_visible_fraction": STOP_THRESHOLD, "model_action_step_deg": FINE_STEP,
            "human_action_step_deg": config["action_step_deg"], "api_retries": 0}

    with lock_directory(output):
        manifest = output / "manifest.json"
        if manifest.is_file() and read_json(manifest) != plan:
            raise ValueError("抽样或实验配置已变更")
        write_json(manifest, plan)
        tracks = {MODEL: {}, "human": {}}
        for name, task in tasks.items():
            human = output / "human" / name / "trajectory.json"
            if human.is_file():
                tracks["human"][name] = read_json(human)
            else:
                row = task["official"]
                panorama = load_panorama(output, dataset, row, task["panorama_sha256"], retained=True)
                tracks["human"][name] = human_track(output, dataset, name, selected[name][2], panorama, row, task)
            complete = output / MODEL / name / "trajectory.json"
            if complete.is_file():
                doc = read_json(complete)
                if "metrics" not in doc:
                    doc.update(task=task, metrics=score_track(doc, task["official"], True))
                    write_json(complete, doc)
                tracks[MODEL][name] = doc
        report = publish(output, tasks, tracks)
        if prepare_only:
            return report
        pending = [name for name in tasks if not (output / MODEL / name).exists()]
        if not pending:
            return report
        key = os.environ.get("DASHSCOPE_API_KEY") or load_api_key(credentials, "remote")
        with token_plan_client(key, 120) as client:
            request = partial(infer, client, key)
            for name in pending:
                task = tasks[name]
                row = task["official"]
                panorama = load_panorama(output, dataset, row, task["panorama_sha256"], retained=True)
                folder = output / MODEL / name
                folder.mkdir(parents=True)  # A started episode stays claimed, even after interruption.
                print(f"{name} · {task['instruction']}", flush=True)
                policy_task = {field: task[field] for field in ("instruction", "initial_pose_deg")}
                doc = run_track(output, MODEL, name, policy_task, panorama, MAX_STEPS, request,
                                camera=CAMERA, numbered=True, attempt_dir=folder)
                doc.update(task=task, metrics=score_track(doc, row, True))
                write_json(folder / "trajectory.json", doc)
                tracks[MODEL][name] = doc
                report = publish(output, tasks, tracks)
                print(f"{name} · {doc['end_reason']} · {len(doc['steps'])} 决策", flush=True)
                if doc["end_reason"] == "api_error":
                    failure = doc["steps"][-1]
                    if failure["diagnostics"].get("interrupted"):
                        break
                    print(failure["error"], flush=True)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--credentials", type=Path, default=ROOT / "configs/token_plan.local.json")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    report = run(args.dataset.resolve(), args.output.resolve(), args.credentials, prepare_only=args.prepare_only)
    if not args.prepare_only and not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
