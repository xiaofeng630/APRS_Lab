"""Register and evaluate the interrupted EXP009 fixed-rollout checkpoint."""

import argparse
import csv
import json
import shutil
from itertools import combinations
from pathlib import Path
from statistics import mean

from data_builder.aprs_small_fov_test import sha
from evaluation import aprs_test, write_json
from evaluation.aprs_egosphere_ablation import oscillations
from evaluation.aprs_exp011 import PROTOCOL_KEYS
from training.aprs_grpo_inputs import MODEL

TRAINING = Path("outputs/training/EXP009_fixed_rollout_train300").resolve()
CHECKPOINT = TRAINING / "checkpoint-00000229-group-000230"
REGISTRY = Path("outputs/evaluation/aprs-test/EXP009_stage229_model").resolve()
RESULT = Path("outputs/evaluation/aprs-test/EXP009_stage229_test200").resolve()
BASELINE = Path("outputs/evaluation/aprs-test/EXP008_smallfov_test200").resolve()
EXP011 = Path("outputs/evaluation/aprs-test/EXP011_cloud_test200_c8").resolve()
SAMPLE = Path("/home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV_200")


def prepare():
    import torch
    from safetensors.torch import load_file

    state = torch.load(CHECKPOINT / "trainer_state.pt", map_location="cpu", weights_only=True)
    summary = json.loads((TRAINING / "summary.json").read_text())
    if (state["global_step"] != 229 or state["cursor"] != {"next_group": 230, "skipped_zero_variance": 1}
            or summary["status"] != "stopped_backend_mismatch"):
        raise ValueError("Unexpected checkpoint state or training termination")
    adapter = CHECKPOINT / "adapter/current"
    source = load_file(str(MODEL / "final_adapter/adapter_model.safetensors"))
    weights = load_file(str(adapter / "adapter_model.safetensors"))
    digest = __import__("hashlib").sha256()
    for key, value in sorted(weights.items()):
        digest.update(key.encode())
        digest.update(memoryview(value.contiguous().view(torch.uint8).numpy()))
    if (digest.hexdigest() != state["current_sha256"] or source.keys() != weights.keys()
            or any(source[key].shape != tensor.shape or tensor.dtype != torch.float32
                   or not torch.isfinite(tensor).all() for key, tensor in weights.items())
            or {int(item["step"].item()) for item in state["optimizer"]["state"].values()} != {229}
            or len(state["optimizer"]["state"]) != len(weights)):
        raise ValueError("Adapter or AdamW checkpoint integrity failure")
    rows = [json.loads(path.read_text()) for path in sorted((TRAINING / "metrics").glob("group-*.json"))]
    updated = [row for row in rows if row["status"] == "updated"]
    if len(updated) != 229:
        raise ValueError("Expected 229 successful optimizer updates")
    fields = ("kl_loss", "behavior_to_current_kl", "clip_fraction", "effective_sample_fraction",
              "gradient_norm", "ratio_mean", "ratio_min", "ratio_max", "policy_loss")
    stats = {}
    for field in fields:
        values = sorted(row[field] for row in updated)
        stats[field] = {"min": min(values), "mean": mean(values), "max": max(values),
                        "p50": values[len(values)//2], "first25_mean": mean(row[field] for row in updated[:25]),
                        "last25_mean": mean(row[field] for row in updated[-25:])}
    REGISTRY.mkdir(parents=True, exist_ok=True)
    link = REGISTRY / "final_adapter"
    if link.exists():
        if link.resolve() != adapter.resolve():
            raise ValueError("Registry adapter path mismatch")
    else:
        link.symlink_to(adapter, target_is_directory=True)
    for filename in ("config.yaml", "dataset_manifest.json"):
        destination = REGISTRY / filename
        if destination.exists() and destination.read_bytes() != (MODEL / filename).read_bytes():
            raise ValueError("Registry protocol source mismatch")
        shutil.copyfile(MODEL / filename, destination)
    fixed_plan = json.loads((TRAINING / "plan.json").read_text())
    rollout_plan = json.loads((Path(fixed_plan["rollout"]) / "run.json").read_text())
    rl = json.loads(Path("/home/xiaofeng/datasets/APRS/APRS_RL_SmallFOV/reward/targets.json").read_text())
    scenes = {rl[name]["official"]["Filename"] for name in rollout_plan["task_ids"]}
    # Keep the original SFT manifest byte-identical and check RL scenes separately.
    catalog = aprs_test.load_full_selection(aprs_test.SMALL_FOV_DATASET)
    if scenes & {item["official"]["Filename"] for item in catalog["tasks"].values()}:
        raise ValueError("Fixed RL scenes overlap selected official Test scenes")
    aprs_test.check_training_overlap(REGISTRY, catalog["tasks"])
    report = {"experiment_id": "EXP009", "training_status": "stopped_backend_mismatch",
              "training_completed": False, "optimizer_steps": 229, "consumed_groups": 230,
              "checkpoint": str(CHECKPOINT), "adapter_path": str(adapter),
              "adapter_sha256": sha(adapter / "adapter_model.safetensors"),
              "adapter_tensors": len(weights), "adapter_parameters": sum(t.numel() for t in weights.values()),
              "current_state_sha256_verified": True, "adamw_steps_verified": True,
              "training_statistics": stats, "stopping_group": rows[-1],
              "initial_source": str(MODEL), "rl_test_scene_overlap": 0}
    write_json(REGISTRY / "registration.json", report)
    with (REGISTRY / "training_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["group_index", "optimizer_steps", *fields])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in updated)
    print(json.dumps(report, indent=2))
    return report


def check_load():
    from training.runtime import setup_local_runtime
    setup_local_runtime()
    import torch
    from transformers import AutoModelForImageTextToText

    from training.aprs_grpo_step import parameter_digest, parameter_groups
    report = json.loads((REGISTRY / "registration.json").read_text())
    base = AutoModelForImageTextToText.from_pretrained(
        "/home/xiaofeng/models/Qwen3-VL-4B-Instruct", dtype=torch.bfloat16, device_map={"": "cpu"},
        attn_implementation="sdpa", local_files_only=True)
    # Create FP32 slots before loading to preserve the saved LoRA bytes.
    from peft import PeftConfig, get_peft_model
    from peft.utils import load_peft_weights

    from training.aprs_grpo_step import restore_adapter
    settings = PeftConfig.from_pretrained(REGISTRY / "final_adapter")
    model = get_peft_model(base, settings, adapter_name="current")
    groups = parameter_groups(model)
    restore_adapter(model, groups["current"], "current", load_peft_weights(REGISTRY / "final_adapter", device="cpu"))
    saved = torch.load(CHECKPOINT / "trainer_state.pt", map_location="cpu", weights_only=True)
    if parameter_digest(groups["current"]) != saved["current_sha256"]:
        raise ValueError("Loaded adapter does not match checkpoint")
    report.update(cpu_model_load_verified=True, loaded_adapter_sha256=saved["current_sha256"])
    write_json(REGISTRY / "registration.json", report)
    print("Verified one BF16 base with the stage229 FP32 LoRA on CPU")


def evaluate():
    registration = json.loads((REGISTRY / "registration.json").read_text())
    if not registration.get("cpu_model_load_verified"):
        raise ValueError("Run prepare and check-load first")
    baseline = json.loads((BASELINE / "manifest.json").read_text())
    names = json.loads((SAMPLE / "sampling.json").read_text())["task_ids"]
    if names != baseline["tasks"] or len(names) != 200:
        raise ValueError("Test200 order does not match EXP008")
    # Recover the metadata-only directory left by the previous wrapper version.
    # The registration is still retained in REGISTRY and is written back after
    # the evaluation engine creates its manifest.
    with aprs_test.lock_directory(RESULT):
        metadata = RESULT / "model_registration.json"
        if (not (RESULT / "manifest.json").exists() and metadata.is_file()
                and {item.name for item in RESULT.iterdir()} <= {".lock", metadata.name}
                and json.loads(metadata.read_text()) == registration):
            metadata.unlink()
    original_served_model = aprs_test.SERVED_MODEL
    aprs_test.SERVED_MODEL = "aprs-exp009-stage229"
    original_page = aprs_test.write_page

    def stage_page(output, view, title):
        view["model_registration"] = registration
        original_page(output, view, title.replace("EXP008", "EXP009 stage229"))
        page = output / "index.html"
        page.write_text(page.read_text().replace("EXP008 · 小 FOV", "EXP009 stage229 · 小 FOV"))
        write_json(output / "model_registration.json", registration)
    aprs_test.write_page = stage_page
    try:
        catalog = aprs_test.load_full_selection(aprs_test.SMALL_FOV_DATASET)
        # Reuse the complete EXP008 local evaluation path and original protocol.
        report = aprs_test.run(aprs_test.SMALL_FOV_DATASET, RESULT, REGISTRY, "http://127.0.0.1:9016/v1",
                              aprs_test.BENCHMARK, catalog, {aprs_test.BENCHMARK: names}, 120, concurrency=2)
        write_json(RESULT / "model_registration.json", registration)
    finally:
        aprs_test.write_page = original_page
        aprs_test.SERVED_MODEL = original_served_model
    aprs_test.print_full_summary(report)


def compare(exp011, *, exp012=None, destination=None):
    directories = {"EXP008": BASELINE, "EXP009": RESULT, "EXP011": exp011}
    if exp012 is not None:
        directories["EXP012"] = exp012
    plans = {name: json.loads((path / "manifest.json").read_text()) for name, path in directories.items()}
    expected = plans["EXP008"]
    tracks = {}
    for name, directory in directories.items():
        plan = plans[name]
        if plan["tasks"] != expected["tasks"] or any(plan[key] != expected[key] for key in PROTOCOL_KEYS):
            raise ValueError(f"Pairing protocol mismatch: {name}")
        folder = "exp011" if plan["selection"] == aprs_test.MAC else "cloud" if plan["selection"] == aprs_test.CLOUD else "exp008"
        tracks[name] = {}
        for task in expected["tasks"]:
            doc = json.loads((directory / folder / task / "trajectory.json").read_text())
            if doc["task_id"] != task or doc["end_reason"] not in ("model_stop", "invalid_action", "step_limit"):
                raise ValueError(f"Incomplete trajectory: {name}/{task}")
            tracks[name][task] = doc
    rows, aggregate = [], {}
    for task in expected["tasks"]:
        reference_task = tracks["EXP008"][task]["task"]
        row = {"task_id": task}
        for name in directories:
            doc = tracks[name][task]
            if doc["task"] != reference_task:
                raise ValueError(f"Task metadata mismatch: {name}/{task}")
            for key in ("success", "detected", "spl_search", "revisits", "moves", "wrong_stop"):
                row[f"{name}_{key}"] = doc["metrics"][key]
            row[f"{name}_oscillations"] = oscillations(doc)
        rows.append(row)
    for name, group in tracks.items():
        metrics = aprs_test.summarize(group, len(group))
        opportunities = sum(max(0, doc["metrics"]["moves"] - 1) for doc in group.values())
        count = sum(oscillations(doc) for doc in group.values())
        aggregate[name] = {key: metrics[key] for key in ("sr_search", "tdr", "spl_search", "revisit_rate")}
        aggregate[name].update(oscillations=count, oscillation_rate=count / opportunities if opportunities else 0,
                               wrong_stop_rate=mean(doc["metrics"]["wrong_stop"] for doc in group.values()))
    paired = {}
    for a, b in combinations(directories, 2):
        paired[f"{b}_minus_{a}"] = {key: aggregate[b][key] - aggregate[a][key] for key in aggregate[a]}
        paired[f"{b}_vs_{a}_success_counts"] = {
            f"{x}_{y}": sum(row[f"{a}_success"] == x and row[f"{b}_success"] == y for row in rows)
            for x in (False, True) for y in (False, True)}
    destination = destination or RESULT / "comparison"
    destination.mkdir(exist_ok=True)
    write_json(destination / "paired.json", {"models": aggregate, "pairs": paired,
               "tasks": len(rows), "EXP009_training_completed": False,
               "oscillation_rate_denominator": "sum(max(MOVE_count - 1, 0))"})
    with (destination / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check-load", "evaluate", "compare"))
    parser.add_argument("--exp011", type=Path, default=EXP011)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "check-load":
        check_load()
    elif args.mode == "evaluate":
        evaluate()
    else:
        compare(args.exp011)


if __name__ == "__main__":
    main()
