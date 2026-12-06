"""Build ShareGPT manifests from HOS-SFT or local ERP annotations."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from models.actions import parse_action, yaw_error

from configs.paths import CONVERSION_DIR, ROOT, RAW_ROOT, image_path
from models.prompts import SYSTEM


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def image_identity(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        return rgb.size, digest


def prepare_manual(source, output, *, samples=False):
    """Use the pre-action RGB and EgoSphere for each saved human label."""
    if samples:
        paths = sorted(source.glob("sample_*/trajectory/trajectory.json"))
    else:
        origin = json.loads((source / "source.json").read_text(encoding="utf-8"))
        require(origin.get("mode") == "local_erp", "expected a local ERP annotation directory")
        paths = sorted(source.glob("train_*/trajectory.json"))
    rows = []
    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["status"] != "saved":
            continue
        scene = doc["annotation"]["image_path"]
        trajectory = f"local_{path.parent.name}"
        if samples:
            sample = path.parent.parent.name
            trajectory = f"local_{sample}"
            previous_id = re.fullmatch(re.escape(trajectory) + r"_trajectory_\d{3,}", doc["trajectory_id"])
            require(doc["sample_id"] == sample and (doc["trajectory_id"] == trajectory or previous_id),
                    f"trajectory provenance mismatch: {path}")
            scene = doc["scene_id"]
        instruction = doc["instruction"]
        for step in doc["steps"]:
            observation = doc["observations"][step["observation_index"]]
            action = json.dumps(step["action"], separators=(",", ":"), allow_nan=False)
            parse_action(action)
            orientation = observation["orientation"]
            images = []
            for key in ("rgb", "egosphere"):
                relative = observation[key]
                image = (path.parent / relative).resolve(strict=True)
                if samples:
                    expected = f"frames/{observation['index']:06d}_{key}.png"
                    require(relative == expected and image == path.parent.resolve() / expected,
                            f"only pre-action observation frames can be exported: {path}")
                images.append(str(image))
            rows.append({
                "scene_id": scene, "trajectory_id": trajectory, "step": step["index"],
                "orientation_deg": [orientation["yaw_deg"], orientation["pitch_deg"]],
                "images": images,
                "system": SYSTEM,
                "conversations": [
                    {"from": "human", "value": (
                        f"Current observation: <image>\nEgoSphere: <image>\nReferring instruction: {instruction}"
                    )},
                    {"from": "gpt", "value": action},
                ],
            })
    require(rows, "no saved annotation steps to export")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "local_sft.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    registry = {"local_sft": {"file_name": "local_sft.jsonl", "formatting": "sharegpt",
                              "columns": {"messages": "conversations", "system": "system", "images": "images"}}}
    (output / "dataset_info.json").write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(rows)} samples to {output / 'local_sft.jsonl'}")


def prepare(source, raw, output):
    require(len({source, output, raw}) == 3 and not output.is_relative_to(raw)
            and not output.is_relative_to(source), "use a separate output directory")
    source_file = source / "sft.jsonl"
    rows = read_jsonl(source_file)
    groups = defaultdict(list)
    rgb_scenes, memory_scenes, panorama_scenes = (defaultdict(set) for _ in range(3))
    scene_panoramas, resolutions = {}, Counter()
    audit = Counter()
    seen_steps = set()
    for row in rows:
        trajectory, step = row["trajectory_id"], row["step"]
        match = re.fullmatch(r"hos_(\d+)_(\d+)", trajectory)
        require(match and type(step) is int and step >= 0, f"invalid sample key: {trajectory} {step}")
        key = (trajectory, step)
        require(key not in seen_steps, f"duplicate sample: {key}")
        seen_steps.add(key)
        groups[trajectory].append(row)

    manifests = []
    for trajectory, samples in sorted(groups.items()):
        scene, task = map(int, trajectory.split("_")[1:])
        folder = source / "trajectories" / trajectory
        log = json.loads((folder / "trajectory.json").read_text())
        require((log["source_scene"], log["source_task"], log["trajectory_id"]) == (scene, task, trajectory),
                f"metadata mismatch: {trajectory}")
        panorama = image_path(log["image_path"], raw_root=raw).resolve(strict=True) if log["image_path"] else None
        if panorama is not None:
            require(panorama.is_relative_to(raw / "hos_sft_panorama" / str(scene)), f"bad panorama: {panorama}")
        if scene not in scene_panoramas and panorama is not None:
            _, digest = image_identity(panorama)
            panorama_scenes[digest].add(scene)
        require(scene_panoramas.setdefault(scene, panorama) == panorama, f"ambiguous panorama: {scene}")
        audit["trajectories_without_panorama"] += panorama is None
        samples.sort(key=lambda row: row["step"])
        require(len(samples) == len(log["steps"]), f"incomplete trajectory: {trajectory}")
        for step, (row, logged) in enumerate(zip(samples, log["steps"])):
            context = f"{trajectory}/{step}"
            instruction = row["instruction"]
            require(row["step"] == logged["step"] == step and instruction == log["instruction"], context)
            require(isinstance(instruction, str) and instruction.strip() and "<image>" not in instruction
                    and "<|" not in instruction, f"invalid instruction: {context}")
            messages = row["conversations"]
            expert = row["expert_action"]
            require([m["from"] for m in messages] == ["human", "gpt"]
                    and messages[0]["value"] == (
                        f"Current observation: <image>\nEgoSphere: <image>\nReferring instruction: {instruction}"
                    ) and json.loads(messages[1]["value"]) == expert == logged["expert_action"],
                    f"invalid source messages: {context}")
            yaw, pitch = row["orientation_deg"]
            require(row["orientation_deg"] == logged["orientation_deg"] and -180 <= yaw < 180
                    and -90 <= pitch <= 90, f"invalid pose: {context}")
            if step == len(samples) - 1:
                require(expert["action"] == "stop" and expert["delta_theta"] == expert["delta_phi"] == 0,
                        f"invalid terminal action: {context}")
                action = {"action": "stop"}
            else:
                action = {field: expert[field] for field in ("action", "delta_theta", "delta_phi")}
                require(action["action"] == "move", f"premature stop: {context}")
                next_yaw, next_pitch = samples[step + 1]["orientation_deg"]
                require(yaw_error(next_yaw, yaw + action["delta_theta"]) < 1e-6
                        and math.isclose(pitch + action["delta_phi"], next_pitch, abs_tol=1e-6),
                        f"action and next pose disagree: {context}")
            label = json.dumps(action, separators=(",", ":"), allow_nan=False)
            parse_action(label)

            names = ["observation.png", "egosphere.png"]
            expected = [folder / f"step_{step:03d}" / name for name in names]
            paths = [source / name for name in row["images"]]
            require(paths == expected and paths == [folder / logged[name] for name in ("observation", "egosphere")],
                    f"image paths or order mismatch: {context}")
            observation, memory = (path.resolve(strict=True) for path in paths)
            source_image = (raw / logged["source_image"]).resolve(strict=True)
            require(source_image == raw / "hos_sft_sharegpt" / f"{scene}_{task}_{step}.png"
                    and (observation == source_image if paths[0].is_symlink()
                         else observation == paths[0] and image_identity(observation) == image_identity(source_image))
                    and memory == paths[1], f"invalid image target: {context}")
            rgb_size, digest = image_identity(observation)
            rgb_scenes[digest].add(scene)
            memory_size, digest = image_identity(memory)
            memory_scenes[digest].add(scene)
            resolutions[f"{rgb_size[0]}x{rgb_size[1]} + {memory_size[0]}x{memory_size[1]}"] += 1
            audit["rgb_symlinks"] += paths[0].is_symlink()
            audit["decoded_image_references"] += 2
            manifests.append({
                "scene_id": scene, "trajectory_id": trajectory, "step": step, "orientation_deg": [yaw, pitch],
                "images": [str(observation), str(memory)], "system": SYSTEM,
                "conversations": [messages[0], {"from": "gpt", "value": label}],
            })

    scenes = sorted(scene_panoramas)
    random.Random(42).shuffle(scenes)
    n = len(scenes)
    train_end, val_end = round(n * 0.8), round(n * 0.9)
    split_scenes = dict(zip(("train", "val", "test"),
                            (scenes[:train_end], scenes[train_end:val_end], scenes[val_end:])))
    require(all(split_scenes.values()), "all splits must have scenes")
    owners = {scene: split for split, members in split_scenes.items() for scene in members}
    for name, identities in (("RGB", rgb_scenes), ("EgoSphere", memory_scenes), ("panorama", panorama_scenes)):
        overlaps = [sorted(members) for members in identities.values() if len({owners[s] for s in members}) > 1]
        require(not overlaps, f"{name} exact-pixel overlaps across splits: {overlaps[:15]}")
        audit[f"cross_split_{name.lower()}_duplicates"] = len(overlaps)

    output.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": 42, "source_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest(),
        "scene_count": n, "trajectory_count": len(groups), "sample_count": len(manifests),
        "image_sizes": resolutions, "audit": audit, "splits": {},
    }
    registry = {}
    for split, members in split_scenes.items():
        selected = [row for row in manifests if owners[row["scene_id"]] == split]
        name = f"hos_{split}.jsonl"
        with (output / name).open("w", encoding="utf-8") as file:
            for row in selected:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts = Counter(parse_action(row["conversations"][1]["value"])["action"] for row in selected)
        report["splits"][split] = {
            "scenes": len(members), "scene_ids": sorted(members), "samples": len(selected),
            "trajectories": len({row["trajectory_id"] for row in selected}), **counts,
        }
        registry[f"hos_{split}"] = {
            "file_name": name, "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system", "images": "images"},
        }
    for name, value in (("dataset_info.json", registry), ("split_report.json", report)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({name: {k: v for k, v in entry.items() if k != "scene_ids"}
                      for name, entry in report["splits"].items()}, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=Path)
    inputs.add_argument("--manual-annotations", type=Path, help="local ERP annotation directory")
    inputs.add_argument("--sample-trajectories", type=Path, help="self-captured samples directory")
    parser.add_argument("--raw", type=Path, default=RAW_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.manual_annotations or args.sample_trajectories) and args.output is None:
        parser.error("manual trajectory export requires --output")
    output = (args.output or ROOT / "outputs/prepare").resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("use an empty output directory")
    if args.sample_trajectories:
        source = args.sample_trajectories.resolve()
        if output.is_relative_to(source):
            parser.error("use an output directory outside the sample tree")
        prepare_manual(source, output, samples=True)
    elif args.manual_annotations:
        prepare_manual(args.manual_annotations.resolve(), output)
    else:
        source = args.source or args.raw / "sft_dataset"
        if args.source is None and not source.is_dir():
            source = CONVERSION_DIR
        prepare(source.resolve(), args.raw.resolve(), output)
