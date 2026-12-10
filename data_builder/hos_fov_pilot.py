"""Render five fixed, paired HOS-SFT trajectories from the official panorama export."""

import argparse
from collections import Counter
from contextlib import ExitStack
from html import escape
from math import atan, degrees, radians, tan
from pathlib import Path
import json
import re
from shutil import rmtree
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from camera.hikvision import Observation
from configs.paths import LEGACY_RAW_ROOT, ROOT
from data_builder.dog_overlay import file_hash, image_rgb
from data_builder.prepare import read_jsonl, require
from memory.egosphere import EgoSphere
from memory.projection import erp_to_perspective
from models.actions import parse_action, yaw_error
from models.prompts import SYSTEM
from tools.aprs_annotator.geometry import ERP_SIZE, HFOV, VFOV

OFFICIAL_RELEASE = "https://huggingface.co/datasets/humanoid-vstar/hos-sft"
OFFICIAL_RENDERER = "https://github.com/THUSI-Lab/Hstar/blob/master/vagen/env/hstar/env.py"
LARGE_HFOV = 100.0
LARGE_SIZE = (960, 720)
SMALL_SIZE = (960, round(960 * tan(radians(VFOV / 2)) / tan(radians(HFOV / 2))))
REVIEW = "HOS_SFT_FOV_Pilot_Review"
PILOT = {
    (100, 0): "Two 90-degree turns followed by a yaw/pitch correction",
    (156, 0): "Six observations, a half-turn and a chain of left turns",
    (29, 0): "Half-turn followed by a downward-only correction",
    (86, 0): "Nonzero initial yaw, revisited view and upward-only correction",
    (24, 3): "Immediate STOP at a nonzero initial yaw",
}
# Manual comparison of the paired RGBs and the original rationale.
REVIEW_NOTES = {
    (100, 0, 0): ("Small FOV crops out the Household Supplies sign cited in the rationale.",),
    (100, 0, 2): ("Small FOV crops out the target Household Paper sign cited in the rationale.",
                  "The original rationale says to submit, while the official action field says rotate."),
    (156, 0, 0): ("Small FOV crops out the news van cited in the rationale.",),
    (156, 0, 3): ("Small FOV crops out the Vanderbilt Ave sign cited in the rationale.",
                  "The original rationale says to submit, while the official action field says rotate."),
    (156, 0, 4): ("The original rationale says to submit, while the official action field says rotate.",),
    (29, 0, 2): ("Small FOV crops out the black ladder cited near the bottom of the large view.",),
    (86, 0, 0): ("Small FOV crops out the Circle Deals sign on the left.",),
    (86, 0, 1): ("Only the bottom of the Circle Deals sign enters the top of the small view.",
                 "The original rationale says to submit, while the official action field says rotate."),
    (86, 0, 2): ("Small FOV crops out the Circle Deals sign at the right edge.",),
    (86, 0, 3): ("Only the bottom of the Circle Deals sign enters the top of the small view.",),
}


def vertical_fov(hfov, size):
    width, height = size
    return degrees(2 * atan(height / width * tan(radians(hfov / 2))))


CAMERAS = {
    "LargeFOV": (LARGE_HFOV, vertical_fov(LARGE_HFOV, LARGE_SIZE), LARGE_SIZE),
    "SmallFOV": (HFOV, VFOV, SMALL_SIZE),
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def source_steps(track, trajectory):
    outputs = track["outputs"]
    require(outputs and track["task"].strip(), f"Empty trajectory: {trajectory}")
    for index, source in enumerate(outputs):
        action = re.fullmatch(r"(rotate|submit)\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", source["action"])
        require(action is not None, f"Unsupported official action: {source['action']}")
        terminal = index == len(outputs) - 1
        if terminal:
            require(action[1] == "submit", f"Missing terminal submit at {trajectory}/{index}")
        else:
            require(action[1] != "submit", f"Submit before final observation at {trajectory}/{index}")
        yaw, pitch = source["input_angles"]
        require(0 <= yaw < 360 and -90 <= pitch <= 90, f"Invalid official pose: {source['input_angles']}")
        turn_yaw, turn_pitch = int(action[2]), int(action[3])
        if terminal:
            require(yaw_error(yaw, turn_yaw) < 1e-6 and pitch == turn_pitch,
                    f"Submit coordinates differ from the final view: {trajectory}")
            label = {"action": "stop"}
        else:
            next_yaw, next_pitch = outputs[index + 1]["input_angles"]
            require(yaw_error(next_yaw, yaw + turn_yaw) < 1e-6 and next_pitch == pitch + turn_pitch,
                    f"Official rotate does not reproduce the next pose at {trajectory}/{index}")
            # The Action-SFT label uses the equivalent shortest circular yaw offset.
            turn_yaw = (turn_yaw + 180) % 360 - 180
            label = {"action": "move", "delta_theta": 180 if turn_yaw == -180 else turn_yaw,
                     "delta_phi": turn_pitch}
        yield parse_action(json.dumps(label, separators=(",", ":")))


def sft_row(scene, trajectory, index, instruction, pose, label, split):
    sample = f"{trajectory}_step_{index:03d}"
    paths = [Path("images") / split / trajectory / f"{index:06d}_{kind}.png"
             for kind in ("rgb", "egosphere")]
    row = {
        "sample_id": sample, "scene_id": scene, "trajectory_id": trajectory, "step": index,
        "orientation_deg": [(pose[0] + 180) % 360 - 180, pose[1]],
        "images": [path.as_posix() for path in paths], "system": SYSTEM,
        "conversations": [
            {"from": "human", "value": "Current observation: <image>\nEgoSphere: <image>\n"
                                       f"Referring instruction: {instruction}"},
            {"from": "gpt", "value": json.dumps(label, separators=(",", ":"))},
        ],
    }
    return row


def render_step(pixels, pose, row, pose_history, memories, previous_view, outputs):
    yaw, pitch = pose
    index = row["step"]
    displays, views = {}, {}
    sample = row["sample_id"]
    for name, (hfov, vfov, size) in CAMERAS.items():
        rgb, _, _ = erp_to_perspective(pixels, yaw, pitch, *size, hfov, vfov)
        memory = memories[name]
        previous_mask = memory.mask
        _, frame = memory.update(Observation(rgb, yaw, pitch, 1.0, hfov, vfov, *size, "", index))
        cumulative_mask = memory.mask
        require(frame.any() and np.array_equal(previous_mask | frame, cumulative_mask)
                and not memory.rgb[~cumulative_mask].any()
                and memory.trajectory == tuple(pose_history), f"Invalid visual memory for {sample}/{name}")
        ego = memory.render()
        views[name] = {
            "frame_pixels": int(frame.sum()), "coverage_fraction": memory.coverage,
            "new_pixels": int((frame & ~previous_mask).sum()),
            "overlap_with_previous_frame_pixels": (
                int((frame & previous_view[name]).sum()) if index else None),
        }
        previous_view[name] = frame
        displays[name] = rgb, ego
        for relpath, array in zip(row["images"], (rgb, ego), strict=True):
            path = outputs[name] / relpath
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(array).save(path, compress_level=3)
    require(not (previous_view["SmallFOV"] & ~previous_view["LargeFOV"]).any()
            and not (memories["SmallFOV"].mask & ~memories["LargeFOV"].mask).any(),
            f"Small-FOV coverage lies outside large-FOV coverage: {sample}")
    return displays, views


def save_comparison(path, displays, row, audit, instruction):
    columns = 576
    panel = Image.new("RGB", (1200, 920), "#111820")
    draw = ImageDraw.Draw(panel)
    title = ImageFont.load_default(size=24)
    font = ImageFont.load_default(size=17)
    pose = audit["official_pose_deg"]
    draw.text((16, 12), f"{row['sample_id']}   |   yaw {pose[0]}°   pitch {pose[1]:+}°",
              font=title, fill="white")
    draw.text((16, 46), instruction, font=font, fill="#e5e9ee")
    label = row["conversations"][1]["value"]
    footer = "STOP target visibility is unscored (no independent target annotation)." if audit["stop"] else ""
    draw.text((16, 73), f"{audit['official_action']}   |   SFT {label}", font=font, fill="#e5e9ee")
    for index, (name, (rgb, ego)) in enumerate(displays.items()):
        x = 16 + index * (columns + 16)
        hfov, vfov, _ = CAMERAS[name]
        coverage = audit["views"][name]["coverage_fraction"]
        draw.text((x, 108), f"{name} RGB   ·   HFOV {hfov:.2f}°   VFOV {vfov:.2f}°",
                  font=font, fill="white")
        draw.text((x, 578), f"EgoSphere   ·   {coverage:.1%} observed", font=font, fill="white")
        for array, y, height in ((rgb, 134, 432), (ego, 604, 288)):
            preview = Image.fromarray(array)
            preview.thumbnail((columns, height), Image.Resampling.LANCZOS)
            panel.paste(preview, (x + (columns - preview.width) // 2, y + (height - preview.height) // 2))
    if footer:
        draw.text((16, 896), footer, font=font, fill="#e5e9ee")
    panel.save(path, compress_level=3)


def write_index(path, tracks):
    sections = []
    for track in tracks:
        title = escape(f"{track['trajectory_id']} · {track['instruction']}")
        figures = []
        for step in track["steps"]:
            sample = escape(step["sample_id"])
            action = escape(step["official_action"])
            notes = escape(" ".join(step["review_notes"]))
            caption = f"{sample} · {action}" + (f"<br>{notes}" if notes else "")
            figures.append(f'<figure><figcaption>{caption}</figcaption>'
                           f'<a href="{sample}.png"><img src="{sample}.png" alt="{sample} FOV comparison" '
                           'width="1200" height="920" loading="lazy"></a></figure>')
        sections.append(f"<section><h2>{title}</h2>{''.join(figures)}</section>")
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>HOS dual-FOV pilot</title><style>'
        'body{font:16px system-ui;margin:24px auto;max-width:1200px;padding:0 12px}'
        'img{display:block;width:100%;height:auto}figure{margin:12px 0 24px}h2{margin-top:2em}'
        '</style><h1>HOS dual-FOV pilot</h1>'
        '<p><a href="pilot_report.json">Paired sample and projection audit</a></p>'
        + "".join(sections) + "</html>\n", encoding="utf-8",
    )


def build(source, outputs, review):
    official_crops = {tuple(row["images"]) for row in read_jsonl(source / "hos_sft_sharegpt.jsonl")}
    local_scenes = {}
    split_report = ROOT / "datasets/action_sft/split_report.json"
    if split_report.is_file():
        for split, entry in json.loads(split_report.read_text())["splits"].items():
            for scene in entry["scene_ids"]:
                require(local_scenes.setdefault(scene, split) == split, f"Local scene leakage: {scene}")

    rows, tracks, panorama_hashes = [], [], set()
    for (scene, task), selection in PILOT.items():
        trajectory = f"hos_{scene}_{task}"
        directory = source / "hos_sft_panorama" / str(scene)
        annotation = directory / "sft.json"
        track = json.loads(annotation.read_text(encoding="utf-8"))[task]
        steps = track["outputs"]
        labels = list(source_steps(track, trajectory))
        crops = tuple(f"hos_sft_sharegpt/{scene}_{task}_{index}.png" for index in range(len(steps)))
        require(crops in official_crops, f"Official ShareGPT index does not match {trajectory}")
        panoramas = sorted(directory.glob("*.jpg"))
        require(len(panoramas) == 1, f"Expected one source panorama for {trajectory}")
        panorama = panoramas[0]
        digest = file_hash(panorama)
        require(digest not in panorama_hashes, f"Repeated panorama: {panorama}")
        panorama_hashes.add(digest)
        with Image.open(panorama) as image:
            pixels = np.asarray(image.convert("RGB"))
        memories = {name: EgoSphere(*ERP_SIZE, center_on_initial_pan=True) for name in CAMERAS}
        audit = {
            "trajectory_id": trajectory, "scene_id": scene, "official_task_index": task,
            "official_split": "train", "prior_project_split": local_scenes.get(scene),
            "selection": selection, "instruction": track["task"],
            "panorama": panorama.relative_to(source).as_posix(), "panorama_sha256": digest,
            "annotation": annotation.relative_to(source).as_posix(), "annotation_sha256": file_hash(annotation),
            "initial_pose_deg": steps[0]["input_angles"], "steps": [],
        }
        previous_view = {}
        pose_history = []
        for index, (step, label, crop) in enumerate(zip(steps, labels, crops, strict=True)):
            yaw, pitch = step["input_angles"]
            pose_history.append((yaw, pitch))
            sample = f"{trajectory}_step_{index:03d}"
            row = sft_row(scene, trajectory, index, track["task"], (yaw, pitch), label, "train")
            check = {
                "sample_id": sample, "official_pose_deg": step["input_angles"],
                "official_action": step["action"], "official_content": step["content"], "official_rgb": crop,
                "stop": label["action"] == "stop", "action_label": label, "views": {},
                "review_notes": REVIEW_NOTES.get((scene, task, index), ()),
            }
            displays, check["views"] = render_step(pixels, (yaw, pitch), row, pose_history,
                                                    memories, previous_view, outputs)
            official = image_rgb(source / crop, LARGE_SIZE).astype(np.int16)
            large = displays["LargeFOV"][0]
            mae = float(np.abs(large.astype(np.int16) - official).mean())
            require(mae < 8, f"Large FOV does not reproduce official crop geometry at {sample}: MAE={mae:.2f}")
            check["official_rgb_mean_absolute_error_0_255"] = mae
            save_comparison(review / f"{sample}.png", displays, row, check, track["task"])
            rows.append(row)
            audit["steps"].append(check)
        tracks.append(audit)

    manifest = "hos_train_pilot.jsonl"
    for name, output in outputs.items():
        hfov, vfov, size = CAMERAS[name]
        (output / manifest).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                                       encoding="utf-8")
        write_json(output / "dataset_info.json", {
            "hos_train_pilot": {
                "file_name": manifest, "formatting": "sharegpt",
                "columns": {"messages": "conversations", "system": "system", "images": "images"},
            },
        })
        write_json(output / "statistics.json", {
            "scope": "five-trajectory pilot", "official_split": "train",
            "trajectories": len(tracks), "samples": len(rows),
            "actions": Counter(parse_action(row["conversations"][1]["value"])["action"] for row in rows),
            "camera": {"hfov_deg": hfov, "vfov_deg": vfov, "rgb_size": size, "egosphere_size": ERP_SIZE,
                       "egosphere_center": "initial_yaw", "egosphere_render": "Dog v2 overlay"},
        })
    write_json(review / "pilot_report.json", {
        "source": str(source), "official_release": OFFICIAL_RELEASE, "official_renderer": OFFICIAL_RENDERER,
        "split_policy": "The HOS-SFT release lists train only. Prior project splits are selection metadata only.",
        "stop_visibility": {
            "metric": "small-FOV target visibility at original STOP", "total": len(tracks),
            "scorable": 0, "visible_count": None, "visibility_rate": None,
            "reason": "SFT annotations have no independent target location or bounding box; submit is the action.",
        },
        "reasoning_policy": "Official content is preserved in each step of this audit. Action SFT uses action-only labels.",
        "review_note_scope": "Manual observations about the pilot RGBs and source rationale; no target scoring.",
        "tracks": tracks,
    })
    write_index(review / "index.html", tracks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LEGACY_RAW_ROOT)
    parser.add_argument("--output-parent", type=Path, default=LEGACY_RAW_ROOT.parent)
    args = parser.parse_args()
    try:
        source = args.source.resolve(strict=True)
        parent = args.output_parent.resolve(strict=True)
        require(not parent.is_relative_to(source), "Output parent must be outside the original dataset")
        names = {name: f"HOS_SFT_{name}" for name in CAMERAS}
        destinations = [parent / name for name in (*names.values(), REVIEW)]
        for path in destinations:
            require(not path.exists() and not path.is_symlink(), f"Output already exists: {path}")
        cv2.setNumThreads(1)
        with TemporaryDirectory(prefix=".hos-fov-pilot-", dir=parent) as temp:
            stage = Path(temp)
            for path in destinations:
                (stage / path.name).mkdir()
            build(source, {name: stage / folder for name, folder in names.items()}, stage / REVIEW)
            with ExitStack() as rollback:
                for path in destinations:
                    path.mkdir()
                    rollback.callback(rmtree, path)
                    for entry in (stage / path.name).iterdir():
                        entry.rename(path / entry.name)
                rollback.pop_all()
        print("\n".join(str(path) for path in destinations))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
