"""Run closed-loop local PTZ evaluation on targets outside the Dog SFT train split."""

import argparse
import json
from collections import Counter
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from camera.hikvision import pan_delta
from data_builder.dog_teacher import capture, initial_rgb, trajectory_metrics
from data_builder.prepare import read_jsonl
from data_builder.teacher import lock_directory
from models.inference import check_service, infer_action
from models.prompts import SYSTEM, SYSTEM_PLAIN_EGOSPHERE
from tools.aprs_annotator.geometry import Scene, pose
from tools.aprs_annotator.samples import DEFAULT_SAMPLES, SAMPLE_NAME, sample_annotation
from tools.aprs_annotator.session import atomic_write, write_json

from . import OUTPUT, utc_now

DOG_SFT = Path("/home/xiaofeng/datasets/APRS_Dog_SFT_v1")
DOG_OVERLAY_SFT = DOG_SFT.with_name("APRS_Dog_SFT_v2_overlay")
MODELS = {"exp004": "aprs-exp004", "exp005": "aprs-exp005", "base4b": "Qwen3-VL-4B-Instruct"}
MAX_STEPS = 10


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_samples(source, sft):
    registry = read_json(sft / "dataset_info.json")
    train_file = sft / registry["dog_train"]["file_name"]
    train = read_jsonl(train_file)
    if not train or any(not row["trajectory_id"].startswith("local_sample_") for row in train):
        raise ValueError("无有效的 Dog SFT 训练集清单")
    prompts = {row["system"] for row in train}
    if len(prompts) != 1 or not next(iter(prompts)).strip():
        raise ValueError("Dog SFT 训练集需要唯一且非空的 System Prompt")
    training_prompt, = prompts
    ids = {row["trajectory_id"].removeprefix("local_") for row in train}
    scenes = {row["scene_id"] for row in train}
    stats = read_json(sft / "statistics.json")
    train_panoramas = set(stats["splits"]["train"]["panorama_files"])
    if not train_panoramas or len(train) != stats["splits"]["train"]["steps"]:
        raise ValueError("训练清单与全景划分记录不匹配")

    files, excluded = {}, []
    for folder in sorted(source.iterdir()):
        if folder.is_symlink() or not folder.is_dir() or not SAMPLE_NAME.fullmatch(folder.name):
            continue
        payload = (folder / "meta.json").read_bytes()
        meta = json.loads(payload)
        files[folder.name] = (meta, sha256(payload).hexdigest())
        if folder.name in ids:
            if meta["image_name"] not in train_panoramas:
                raise ValueError(f"训练样本的全景不在训练划分记录中：{folder.name}")
            scenes.update((meta["source_sha256"], meta.get("scene_id") or meta["source_sha256"]))
    if not ids <= files.keys():
        raise ValueError("在样本目录中找不到全部训练样本，无法核对同源全景")

    eligible = {}
    for name, (meta, identity) in files.items():
        if (name in ids or meta["image_name"] in train_panoramas or meta["source_sha256"] in scenes
                or meta.get("scene_id") in scenes):
            excluded.append(name)
        else:
            eligible[name] = {"metadata_sha256": identity, "panorama": meta["image_name"]}
    selection = {"source_samples": len(files), "excluded_train_or_same_panorama": len(excluded),
                 "eligible_samples": len(eligible), "training_rows": len(train),
                 "training_panoramas": sorted(train_panoramas),
                 "training_manifest_sha256": sha256(train_file.read_bytes()).hexdigest()}
    return eligible, selection, training_prompt


def run_sample(source, output, name, entry, model, request, *, overlay=False):
    sample = source / name
    directory = output / model / name
    (directory / "frames").mkdir(parents=True, exist_ok=True)
    payload = (sample / "meta.json").read_bytes()
    if sha256(payload).hexdigest() != entry["metadata_sha256"]:
        raise ValueError(f"样本元数据已变更：{sample}")
    row = sample_annotation(sample)
    scene = Scene(source, row)
    initial = pose(row["Pt_Theta"], row["Pt_Phi"])
    doc = {"sample_id": name, "scene_id": row["source_sha256"], "instruction": row["Description"],
           "initial_orientation": initial, "target_orientation": pose(row["Box_Theta"], row["Box_Phi"]),
           "observations": [], "steps": []}
    capture(doc, directory, scene, initial, initial_rgb(sample, json.loads(payload)), overlay=overlay)
    reason = "step_limit"
    destination = directory / "trajectory.json"
    for index in range(MAX_STEPS):
        before = doc["observations"][-1]
        pt = before["orientation"]
        with Image.open(directory / before["rgb"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        if overlay:
            with Image.open(directory / before["egosphere"]) as image:
                memory_rgb = np.asarray(image.convert("RGB"))
        else:
            memory_rgb = scene.memory.rgb
        reply = request(rgb, memory_rgb, row["Description"], pan=pt["yaw_deg"], tilt=pt["pitch_deg"])
        step = {"index": index, "observation_index": before["index"], "result_observation_index": before["index"],
                "before": pt, "after": pt, "action": None, "raw_response": reply.diagnostics.get("content"),
                "api": {"requested": True, "usage": reply.usage, "elapsed_seconds": reply.elapsed_seconds,
                        "finish_reason": reply.diagnostics.get("finish_reason")}}
        doc["steps"].append(step)
        if reply.validation_error is not None:
            step["error"] = reply.validation_error
            step["raw_response"] = step["raw_response"] or reply.raw_response
            reason = ("invalid_action" if reply.diagnostics.get("response_received")
                      and not reply.diagnostics.get("model_mismatch") else "api_error")
            break
        action = reply.action
        step["action"] = {"action": action.action}
        if action.action == "stop":
            reason = "model_stop"
            break
        step["action"].update(delta_theta=action.delta_theta, delta_phi=action.delta_phi)
        next_pose = pose(pan_delta(action.target_pan, 0), action.target_tilt)
        capture(doc, directory, scene, next_pose, overlay=overlay)
        step.update(after=next_pose, result_observation_index=doc["observations"][-1]["index"])
        write_json(destination, doc)
    doc["end_reason"] = reason
    doc["metrics"] = trajectory_metrics(doc)
    valid_stop = reason == "model_stop" and doc["metrics"]["final_box_visible_fraction"] >= .8
    doc["metrics"].update(success=valid_stop, valid_stop=valid_stop)
    write_json(destination, doc)
    return doc


def publish_view(output, plan, completed):
    report = {key: plan[key] for key in ("selection", "models", "max_steps", "system_prompt_sha256")}
    if "egosphere_mode" in plan:
        report["egosphere_mode"] = plan["egosphere_mode"]
    report.update(updated_at=utc_now(), summaries={})
    view = {}
    for model in plan["models"]:
        tracks = completed[model]
        results = [{"sample_id": name, **doc["metrics"]} for name, doc in tracks.items()]
        summary = {"samples": len(results), "planned": len(plan["samples"]),
                   "valid_stops": sum(row["valid_stop"] for row in results),
                   "end_reasons": dict(Counter(row["end_reason"] for row in results)),
                   "wrong_stops": sum(row["wrong_stop"] for row in results),
                   "results": results}
        report["summaries"][model] = summary
        if tracks:
            view[model] = {"summary": {k: v for k, v in summary.items() if k != "results"}, "tracks": tracks}
    write_json(output / "summary.json", report)
    if view:
        template = Path(__file__).with_name("dog_rollout.html").read_text(encoding="utf-8")
        payload = json.dumps(view, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
        atomic_write(output / "index.html", template.replace("__TRAJECTORY_DATA__", payload).encode("utf-8"))


def run(args):
    overlay = args.egosphere_mode == "overlay"
    if ("exp005" in args.models and not overlay) or ("exp004" in args.models and overlay):
        raise ValueError("EXP005 使用 overlay，EXP004 使用 raw。请分别运行评测。")
    source = args.source.resolve(strict=True)
    sft = (args.sft or (DOG_OVERLAY_SFT if overlay else DOG_SFT)).resolve(strict=True)
    if read_json(sft / "statistics.json")["camera"].get("egosphere_render", "raw") != args.egosphere_mode:
        raise ValueError("评测渲染模式与 SFT 数据集不一致")
    training_mode = args.prompt_mode == "training"
    if overlay and not training_mode:
        raise ValueError("overlay 模式须复用训练集提示词")
    folder = "nontrain" if training_mode else "nontrain-plain-ego"
    output = (args.output or OUTPUT / ("exp005" if overlay else "exp004") / folder).resolve()
    if overlay and output.is_relative_to((OUTPUT / "exp004").resolve()):
        raise ValueError("overlay 评测须使用独立于 EXP004 的目录")
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in (source.parent, sft)):
        raise ValueError("评测结果目录须与原始数据目录分开")
    eligible, selection, training_prompt = select_samples(source, sft)
    prompt = training_prompt if training_mode else SYSTEM_PLAIN_EGOSPHERE
    names = list(dict.fromkeys(args.sample)) if args.sample else list(eligible)
    if any(name not in eligible for name in names):
        raise ValueError("指定样本不存在或属于训练全景")
    if args.limit:
        names = names[:args.limit]
    if not names:
        raise ValueError("没有可评测的非训练样本")
    selection["selected_samples"] = len(names)
    plan = {"source": str(source), "sft": str(sft), "selection": selection,
            "models": list(dict.fromkeys(args.models)), "max_steps": MAX_STEPS,
            "system_prompt": prompt, "system_prompt_sha256": sha256(prompt.encode()).hexdigest(),
            "base_url": args.base_url, "samples": {name: eligible[name] for name in names}}
    if overlay:
        plan["egosphere_mode"] = args.egosphere_mode
    print(f"样本 {selection['source_samples']}，排除训练及同全景 {selection['excluded_train_or_same_panorama']}，"
          f"可用 {len(eligible)}，本次 {len(names)}", flush=True)

    with lock_directory(output):
        path = output / "manifest.json"
        if path.exists():
            recorded = read_json(path)
            # The original Dog rollout always used SYSTEM and did not record its fingerprint.
            legacy_plan = {key: value for key, value in plan.items() if not key.startswith("system_prompt")}
            legacy_match = training_mode and prompt == SYSTEM and recorded == legacy_plan
            if recorded != plan and not legacy_match:
                raise ValueError("同目录已有不同的评测计划，请使用新 --output")
        else:
            write_json(path, plan)
        completed = {tag: {} for tag in plan["models"]}
        for model in plan["models"]:
            for name in names:
                result = output / model / name / "trajectory.json"
                if result.is_file():
                    doc = read_json(result)
                    if doc.get("end_reason") and doc["end_reason"] != "api_error":
                        completed[model][name] = doc
        if any(completed.values()):
            publish_view(output, plan, completed)
        for model in plan["models"]:
            missing = [name for name in names if name not in completed[model]]
            if not missing:
                continue
            connection = {"base_url": args.base_url, "served_model": MODELS[model]}
            check_service(**connection)

            request = partial(infer_action, **connection, strict_response=True, timeout=args.timeout,
                              temperature=0.0, top_p=1.0, max_tokens=64, system_prompt=prompt)

            for name in missing:
                doc = run_sample(source, output, name, eligible[name], model, request, overlay=overlay)
                completed[model][name] = doc
                print(model, name, doc["end_reason"], len(doc["steps"]),
                      f"{doc['metrics']['final_box_visible_fraction']:.1%}", flush=True)
                publish_view(output, plan, completed)
                if doc["end_reason"] == "api_error":
                    raise RuntimeError(f"推理服务失败，已保留进度：{doc['steps'][-1]['error']}")
        print(output / "index.html", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(DEFAULT_SAMPLES))
    parser.add_argument("--sft", type=Path, help="默认按 EgoSphere 模式选择对应 Dog SFT 数据集")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:9002/v1")
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--egosphere-mode", choices=("raw", "overlay"), default="raw",
                        help="raw 使用纯视觉记忆，overlay 使用与 EXP005 训练相同的标记")
    parser.add_argument("--prompt-mode", choices=("training", "plain-ego"), default="training",
                        help="默认复用训练集 System Prompt，plain-ego 用于提示词对照")
    parser.add_argument("--sample", action="append", help="可重复指定，默认选择全部非训练样本")
    parser.add_argument("--limit", type=int, help="仅运行排序后的前 N 条")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if args.models is None:
        args.models = ["exp005" if args.egosphere_mode == "overlay" else "exp004"]
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 须为正整数")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
