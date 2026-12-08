"""Rebuild the Dog SFT v1 EgoSphere images with spatial marks, without relabeling."""

import argparse
import json
from collections import Counter
from hashlib import file_digest, sha256
from math import isclose, isfinite
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from camera.hikvision import Observation
from configs.paths import ROOT
from data_builder.prepare import read_jsonl, require
from memory.egosphere import EgoSphere
from models.actions import parse_action, yaw_error
from models.prompts import SYSTEM
from tools.aprs_annotator.geometry import ERP_SIZE, HFOV, RGB_SIZE, VFOV
from training.exp004 import SPLIT_SIZES

V1 = Path("/home/xiaofeng/datasets/APRS_Dog_SFT_v1")
V2 = V1.with_name("APRS_Dog_SFT_v2_overlay")
PREVIEWS = ROOT / "outputs/evaluation/exp005/overlay_previews"


def image_rgb(path, size):
    with Image.open(path) as image:
        require(image.format == "PNG" and image.mode == "RGB" and image.size == size, f"Invalid PNG: {path}")
        return np.asarray(image)


def check_image_path(source, path, split, trajectory, step, kind):
    path = Path(path)
    expected = Path("images") / split / trajectory.removeprefix("local_") / f"{step:06d}_{kind}.png"
    require(path == expected and (source / path).resolve(strict=True) == source / path, f"Invalid image path: {path}")
    return path


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def build(source, output):
    stats = json.loads((source / "statistics.json").read_text())
    camera = stats["camera"]
    require(camera == {"hfov_deg": HFOV, "vfov_deg": VFOV, "rgb_size": list(RGB_SIZE),
                       "egosphere_size": list(ERP_SIZE), "egosphere_center": "initial_yaw"},
            "Expected original Dog SFT camera and raw EgoSphere")
    owners = {}
    selected = {}
    rng = Random(42)
    registry = source / "dataset_info.json"
    copyfile(registry, output / registry.name)
    for split, expected_count in SPLIT_SIZES.items():
        path = source / f"dog_{split}.jsonl"
        rows = read_jsonl(path)
        split_stats = stats["splits"][split]
        require(len(rows) == expected_count == split_stats["steps"], f"Invalid row count: {split}")
        for key in ("scene_groups", "panorama_files"):
            for name in split_stats[key]:
                require(owners.setdefault((key, name), split) == split, f"Split overlap: {name}")
        trajectories = {}
        for row in rows:
            name = row["trajectory_id"]
            require(name.startswith("local_sample_") and name.removeprefix("local_sample_").isdigit(),
                    f"Invalid trajectory ID: {name}")
            for kind, identity in (("trajectory", name), ("scene", row["scene_id"])):
                require(owners.setdefault((kind, identity), split) == split, f"Split overlap: {identity}")
            trajectories.setdefault(name, []).append(row)
        require(len(trajectories) == split_stats["trajectories"], f"Invalid trajectory count: {split}")
        chosen = rng.choice(sorted(trajectories))
        selected[split] = (chosen, trajectories[chosen])
        image_bytes = 0
        actions = Counter()
        for name, track in trajectories.items():
            memory = EgoSphere(*ERP_SIZE, center_on_initial_pan=True)
            previous = None
            scene = track[0]["scene_id"]
            for step, row in enumerate(track):
                context = f"{name}/{step}"
                require(row["step"] == step and row["scene_id"] == scene and row["system"] == SYSTEM,
                        f"Invalid step, scene or prompt: {context}")
                user, label = row["conversations"]
                require([user["from"], label["from"]] == ["human", "gpt"]
                        and user["value"].count("<image>") == 2
                        and user["value"].startswith("Current observation: <image>\nEgoSphere: <image>\nReferring instruction: ")
                        and user["value"].split("Referring instruction: ", 1)[1].strip(), f"Invalid messages: {context}")
                yaw, pitch = row["orientation_deg"]
                require(isfinite(yaw) and -180 <= yaw <= 180 and isfinite(pitch) and -90 <= pitch <= 90,
                        f"Invalid orientation: {context}")
                if previous:
                    last_yaw, last_pitch, last_action = previous
                    require(yaw_error(yaw, last_yaw + last_action["delta_theta"]) < 1e-6
                            and isclose(pitch, last_pitch + last_action["delta_phi"], rel_tol=0, abs_tol=1e-6),
                            f"Observation does not follow previous MOVE: {context}")
                rgb_path, ego_path = (check_image_path(source, value, split, name, step, kind)
                                      for value, kind in zip(row["images"], ("rgb", "egosphere"), strict=True))
                rgb = image_rgb(source / rgb_path, RGB_SIZE)
                raw = image_rgb(source / ego_path, ERP_SIZE)
                memory.update(Observation(rgb, yaw, pitch, 1.0, HFOV, VFOV, *RGB_SIZE, "", step))
                require(np.array_equal(raw, memory.rgb), f"Raw replay does not match v1: {context}")
                overlay = memory.render()
                (output / rgb_path).parent.mkdir(parents=True, exist_ok=True)
                copyfile(source / rgb_path, output / rgb_path)
                Image.fromarray(overlay).save(output / ego_path, compress_level=3)
                require(not np.array_equal(raw, overlay)
                        and np.array_equal(overlay, image_rgb(output / ego_path, ERP_SIZE)),
                        f"Unexpected overlay PNG: {context}")
                for kind, pixels in (("rgb", rgb), ("egosphere", overlay)):
                    key = kind, sha256(pixels.tobytes()).hexdigest()
                    require(owners.setdefault(key, split) == split, f"Identical {kind} crosses splits: {context}")
                require(file_hash(source / rgb_path) == file_hash(output / rgb_path), f"RGB differs: {context}")
                image_bytes += (output / rgb_path).stat().st_size + (output / ego_path).stat().st_size
                # The current action is read only after the pre-action image is materialized.
                action = parse_action(label["value"])
                require((action["action"] == "stop") == (step == len(track) - 1), f"Invalid STOP: {context}")
                actions[action["action"]] += 1
                previous = yaw, pitch, action
        require(actions == {kind: split_stats[kind] for kind in ("move", "stop")}, f"Action counts differ: {split}")
        copyfile(path, output / path.name)
        manifest_bytes = path.stat().st_size
        size_bytes = image_bytes + manifest_bytes
        split_stats.update(image_bytes=image_bytes, manifest_bytes=manifest_bytes,
                           size_bytes=size_bytes, size_mib=round(size_bytes / 2**20, 2))
        print(f"{split}: {len(trajectories)} trajectories, {len(rows)} steps", flush=True)
    camera["egosphere_render"] = "overlay"
    stats["dataset"] = V2.name
    totals = stats["totals"]
    require(totals["trajectories"] == 100 and totals["steps"] == 402 and totals["move"] == 302 and totals["stop"] == 100,
            "Unexpected Dog SFT v1 totals")
    size_bytes = sum(split["size_bytes"] for split in stats["splits"].values()) + registry.stat().st_size
    totals.update(image_bytes=sum(split["image_bytes"] for split in stats["splits"].values()),
                  size_bytes=size_bytes, size_mib=round(size_bytes / 2**20, 2))
    stats["integrity"].update(raw_replay_exact=402, rgb_byte_identical=402, overlay_png_verified=402,
                              manifests_byte_identical=True, cross_split_exact_rgb_overlap=0,
                              cross_split_exact_egosphere_overlap=0)
    (output / "statistics.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    readme = (source / "README.md").read_text(encoding="utf-8").replace("APRS Dog SFT v1", "APRS Dog SFT v2 Overlay")
    readme = readme.replace(V1.name, V2.name).replace("图像均保留原始 PNG 字节。",
        "当前 RGB 保留原始 PNG 字节。EgoSphere 使用 `EgoSphere.render()` 添加 30° 网格、橙色历史运动箭头"
        "和浅蓝色当前准星。每步只使用当前及此前的观测和已执行动作。数据行与 v1 逐字节一致。")
    (output / "README.md").write_text(readme + "\n总字节数统计包含图像、JSONL 和数据注册文件。\n", encoding="utf-8")
    return selected


def save_previews(source, output, directory, selected):
    directory.mkdir(parents=True, exist_ok=False)
    for split, (name, rows) in selected.items():
        width, height = ERP_SIZE
        header = 28
        sheet = Image.new("RGB", (width * 2, (height + header) * len(rows)), (20, 23, 28))
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(rows):
            top = i * (height + header)
            yaw, pitch = row["orientation_deg"]
            action = parse_action(row["conversations"][1]["value"])["action"].upper()
            draw.text((8, top + 6), f"Step {i}   Original   yaw {yaw:+.1f} / pitch {pitch:+.1f}", fill="white")
            draw.text((width + 8, top + 6), f"Step {i}   Overlay   before {action}", fill="white")
            ego = row["images"][1]
            for col, root in enumerate((source, output)):
                with Image.open(root / ego) as image:
                    sheet.paste(image, (col * width, top + header))
        sheet.save(directory / f"{split}_{name}.jpg", quality=92, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=V1)
    parser.add_argument("--output", type=Path, default=V2)
    parser.add_argument("--previews", type=Path)
    args = parser.parse_args()
    try:
        source, output = args.source.resolve(strict=True), args.output.resolve()
        previews = args.previews.resolve() if args.previews else None
        for path in (output, previews) if previews else (output,):
            require(not path.exists() and not path.is_relative_to(source), f"Expected a new output directory: {path}")
        if previews:
            require(not previews.is_relative_to(output) and not output.is_relative_to(previews),
                    "Keep comparison images outside the dataset")
        with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
            staging = Path(temporary) / "dataset"
            staging.mkdir()
            selected = build(source, staging)
            staging.rename(output)
        if previews:
            save_previews(source, output, previews, selected)
        print(output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
