"""Audit cutoff, dual-image tokens and exact assistant labels with the SFT processor."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .runtime import HOS_LORA_EXPERIMENTS, inference_args, load_config, register_template, setup_local_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=("lora", *HOS_LORA_EXPERIMENTS), default="lora")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    setup_local_runtime()
    import torch
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.model import load_tokenizer

    from data_builder.prepare import read_jsonl, require
    from configs.paths import CONVERSION_DIR, RAW_ROOT, image_path
    from models.actions import parse_action
    from models.prompts import SYSTEM
    from .exp001 import SPLIT_SIZES, dataset_manifest

    torch.set_num_threads(2)
    register_template()
    config = load_config(args.config)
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
    manifest = dataset_manifest(directory)
    report = {"cutoff_len": data_args.cutoff_len, "splits": {}}
    seen_scenes = set()
    for split, size in SPLIT_SIZES.items():
        lengths = []
        scenes, steps, actions = set(), set(), Counter()
        rows = read_jsonl(directory / f"hos_{split}.jsonl")
        for row in rows:
            scene, trajectory, step = row["scene_id"], row["trajectory_id"], row["step"]
            context = f"{trajectory}/{step}"
            prefix, trajectory_scene, task = trajectory.split("_")
            require(prefix == "hos" and int(trajectory_scene) == scene and step >= 0
                    and (trajectory, step) not in steps, f"Invalid sample key: {context}")
            scenes.add(scene)
            steps.add((trajectory, step))
            images = [image_path(name).resolve(strict=True) for name in row["images"]]
            expected_images = [
                RAW_ROOT / "hos_sft_sharegpt" / f"{scene}_{task}_{step}.png",
                CONVERSION_DIR / "trajectories" / trajectory / f"step_{step:03d}" / "egosphere.png",
            ]
            require(images == expected_images, f"Wrong RGB/EgoSphere paths or order: {context}")
            user, assistant = (message["value"] for message in row["conversations"])
            require(row["system"] == SYSTEM and [item["from"] for item in row["conversations"]] == ["human", "gpt"]
                    and user.startswith("Current observation: <image>\nEgoSphere: <image>\nReferring instruction: ")
                    and user.count("<image>") == 2, f"Invalid prompt: {context}")
            actions[parse_action(assistant)["action"]] += 1
            ids, labels = processor._encode_data_example(
                [{"role": "user", "content": user}], [{"role": "assistant", "content": assistant}],
                row["system"], "", [str(image) for image in images], [], [],
            )
            expected = tokenizer.encode(assistant + "<|im_end|>", add_special_tokens=False)
            if (len(ids) >= data_args.cutoff_len or len(ids) != len(labels) or ids.count(start) != 2
                    or ids[-len(expected):] != expected
                    or labels != [-100] * (len(ids) - len(expected)) + expected):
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
        expected = manifest["splits"][split]
        require(len(lengths) == size and scenes == set(expected["scene_ids"]) and not scenes & seen_scenes
                and len({trajectory for trajectory, _ in steps}) == expected["trajectories"]
                and actions == {name: expected[name] for name in ("move", "stop")}, f"Invalid split: {split}")
        seen_scenes.update(scenes)
        report["splits"][split] = {"samples": len(lengths), "scenes": len(scenes), "actions": actions,
                                    "manifest_sha256": expected["sha256"],
                                    "sequence_tokens_min": min(lengths), "sequence_tokens_max": max(lengths)}
        print(split, report["splits"][split], flush=True)
    report["visual_token_counts"] = [{"rgb": rgb, "egosphere": memory, "samples": n}
                                     for (rgb, memory), n in sorted(counts.items())]
    experiment_id = HOS_LORA_EXPERIMENTS.get(args.config)
    filename = f"{experiment_id}_token_audit.json" if experiment_id else "token_audit.json"
    output = args.output or Path(config["output_dir"]).parent / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
