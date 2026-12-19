"""Audit cutoff, dual-image tokens and exact assistant labels with the SFT processor."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .runtime import (
    APRS_SMALL_FOV_EXPERIMENTS,
    DOG_LORA_EXPERIMENTS,
    EXP005_CONFIG,
    HOS_FOV_LORA_EXPERIMENTS,
    LORA_EXPERIMENTS,
    inference_args,
    load_config,
    register_template,
    setup_local_runtime,
)


def audit_config(config, *, dog=False, overlay=False, experiment_id=None):
    import torch
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.model import load_tokenizer

    from configs.paths import CONVERSION_DIR, RAW_ROOT, image_path
    from data_builder.prepare import read_jsonl, require
    from models.actions import parse_action
    from models.prompts import SYSTEM

    from .exp001 import SPLIT_SIZES, dataset_manifest

    torch.set_num_threads(2)
    register_template()
    model_args, data_args, _, _ = inference_args(config)
    data_args.cutoff_len = config["cutoff_len"]
    data_args.train_on_prompt = config["train_on_prompt"]
    module = load_tokenizer(model_args)
    tokenizer = module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    processor = SupervisedDatasetProcessor(template=template, data_args=data_args, **module)
    pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    counts = Counter()
    directory = Path(config["dataset_dir"])
    fov = experiment_id in HOS_FOV_LORA_EXPERIMENTS.values()
    aprs = experiment_id in APRS_SMALL_FOV_EXPERIMENTS.values()
    expected_system = SYSTEM
    if aprs:
        from tools.aprs_annotator.small_fov_session import SYSTEM as APRS_SMALL_FOV_SYSTEM, system_prompt

        if experiment_id in ("EXP016", "EXP017"):
            expected_system = system_prompt(5, numbered=experiment_id == "EXP016")
        else:
            expected_system = APRS_SMALL_FOV_SYSTEM
    if dog:
        from .exp004 import dataset_manifest as dog_manifest

        manifest = dog_manifest(directory, overlay=overlay)
        splits = ("train", "val")
    else:
        manifest = dataset_manifest(directory, experiment_id=experiment_id)
        splits = ("train",) if aprs else SPLIT_SIZES
    report = {"cutoff_len": data_args.cutoff_len, "splits": {}}
    seen_scenes = set()
    ranked = {}
    for split in splits:
        lengths = []
        scenes, steps, actions = set(), set(), Counter()
        ranked[split] = []
        expected = manifest["splits"][split]
        rows = read_jsonl(Path(expected["path"]))
        for row in rows:
            scene, trajectory, step = row["scene_id"], row["trajectory_id"], row["step"]
            context = f"{trajectory}/{step}"
            require(step >= 0 and (trajectory, step) not in steps, f"Invalid sample key: {context}")
            scenes.add(scene)
            steps.add((trajectory, step))
            if dog or fov or aprs:
                if dog:
                    require(trajectory.startswith("local_sample_"), f"Invalid Dog SFT trajectory: {context}")
                images = [(directory / name).resolve(strict=True) for name in row["images"]]
                ego_suffix = "_egosphere_numbered.png" if aprs else "_egosphere.png"
                if experiment_id == "EXP017":
                    ego_suffix = "_egosphere_unmarked.png"
                require(len(images) == 2 and images[0].name.endswith("_rgb.png")
                        and images[1].name.endswith(ego_suffix), f"Wrong RGB/EgoSphere order: {context}")
            else:
                prefix, trajectory_scene, task = trajectory.split("_")
                require(prefix == "hos" and int(trajectory_scene) == scene, f"Invalid sample key: {context}")
                images = [image_path(name).resolve(strict=True) for name in row["images"]]
                expected_images = [
                    RAW_ROOT / "hos_sft_sharegpt" / f"{scene}_{task}_{step}.png",
                    CONVERSION_DIR / "trajectories" / trajectory / f"step_{step:03d}" / "egosphere.png",
                ]
                require(images == expected_images, f"Wrong RGB/EgoSphere paths or order: {context}")
            user, assistant = (message["value"] for message in row["conversations"])
            require(row["system"] == expected_system
                    and [item["from"] for item in row["conversations"]] == ["human", "gpt"]
                    and user.startswith("Current observation: <image>\nEgoSphere: <image>\nReferring instruction: ")
                    and user.count("<image>") == 2, f"Invalid prompt: {context}")
            action = parse_action(assistant)["action"]
            actions[action] += 1
            ids, labels = processor._encode_data_example(
                [{"role": "user", "content": user}], [{"role": "assistant", "content": assistant}],
                row["system"], "", [str(image) for image in images], [], [],
            )
            target_ids = tokenizer.encode(assistant + "<|im_end|>", add_special_tokens=False)
            if (len(ids) >= data_args.cutoff_len or len(ids) != len(labels) or ids.count(start) != 2
                    or ids[-len(target_ids):] != target_ids
                    or labels != [-100] * (len(ids) - len(target_ids)) + target_ids):
                raise ValueError(f"Bad SFT tokenization: {row['trajectory_id']}/{row['step']}")
            image_token_counts = []
            for idx, token in enumerate(ids):
                if token == start:
                    end = idx + 1
                    while end < len(ids) and ids[end] == pad:
                        end += 1
                    image_token_counts.append(end - idx - 1)
            if any(count <= 0 for count in image_token_counts) or sum(image_token_counts) != ids.count(pad):
                raise ValueError(f"Bad image token expansion: {row['trajectory_id']}/{row['step']}")
            counts[tuple(image_token_counts)] += 1
            lengths.append(len(ids))
            if dog:
                ranked[split].append((row, {"input_tokens": len(ids), "visual_tokens": image_token_counts,
                                            "action": action}))
        require(len(lengths) == expected["samples"] and scenes == set(expected["scene_ids"]) and not scenes & seen_scenes
                and len({trajectory for trajectory, _ in steps}) == expected["trajectories"]
                and actions == {name: expected[name] for name in ("move", "stop")}, f"Invalid split: {split}")
        seen_scenes.update(scenes)
        report["splits"][split] = {"samples": len(lengths), "scenes": len(scenes), "actions": actions,
                                    "manifest_sha256": expected["sha256"],
                                    "sequence_tokens_min": min(lengths), "sequence_tokens_max": max(lengths)}
        print(split, report["splits"][split], flush=True)
    report["visual_token_counts"] = [{"rgb": rgb, "egosphere": memory, "samples": n}
                                     for (rgb, memory), n in sorted(counts.items())]
    return report, ranked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=("lora", *LORA_EXPERIMENTS), default="lora")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    setup_local_runtime()
    config = load_config(args.config)
    experiment_id = LORA_EXPERIMENTS.get(args.config)
    report, _ = audit_config(config, dog=args.config in DOG_LORA_EXPERIMENTS, overlay=args.config == EXP005_CONFIG,
                             experiment_id=experiment_id)
    filename = f"{experiment_id}_token_audit.json" if experiment_id else "token_audit.json"
    output = args.output or Path(config["output_dir"]).parent / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
