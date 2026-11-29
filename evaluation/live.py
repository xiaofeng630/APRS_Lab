"""Run one continuous PT search with a Hikvision camera and a served model."""

import argparse
import json
import math
import os
import sys
from dataclasses import asdict
from time import perf_counter

from PIL import Image

from camera.hikvision import HikCamera, pan_delta
from memory.egosphere import EgoSphere
from models.inference import check_service, infer_action
from . import (OUTPUT, add_model_args, error_info, finish_run, inference_settings, new_run,
               positive_int, write_json)

ERP_SIZE = (1024, 512)


def pose_of(observation):
    return {axis: getattr(observation, axis) for axis in ("pan", "tilt", "zoom")}


def capture(camera, memory, directory, revisit_deg):
    observation = camera.observe()
    revisit = any(abs(pan_delta(observation.pan, pan)) <= revisit_deg
                  and abs(observation.tilt - tilt) <= revisit_deg
                  for pan, tilt in memory.trajectory)
    memory.update(observation)
    rendered = memory.render()
    Image.fromarray(observation.rgb).save(directory / "rgb.png")
    Image.fromarray(rendered).save(directory / "egosphere.png")
    info = {"observation": observation.metadata(), "coverage": memory.coverage, "revisit": revisit}
    return observation, rendered, info


def confirm_result(final_rgb):
    if not sys.stdin.isatty():
        return None
    print(f"最终观测 {final_rgb}", flush=True)
    while True:
        try:
            answer = input("人工确认目标已找到且对准？[y/n/Enter=跳过] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if answer in ("", "y", "n"):
            return {"y": True, "n": False, "": None}[answer]


def run(args, *, output=OUTPUT, camera_factory=HikCamera, confirm=confirm_result):
    config, connection = inference_settings(args)
    if not args.target.strip() or "<image>" in args.target or "<|" in args.target:
        raise ValueError("目标不可为空或含图像占位符或模板标记")
    initial = args.initial_pt
    if initial and (not math.isfinite(initial[0]) or not -90 <= initial[1] <= 90):
        raise ValueError("初始 Pan 须有限且 Tilt 须在 [-90°, 90°]")
    if not 0 < args.revisit_deg <= 180:
        raise ValueError("--revisit-deg 须在 (0°, 180°] 内")
    config.update(target=args.target, scene=args.scene, requested_initial_pt=list(initial) if initial else None,
                  max_steps=args.max_steps, revisit_degrees=args.revisit_deg, egosphere_size=list(ERP_SIZE),
                  egosphere_center="initial_pan", camera_id=args.camera_host, camera_port=args.camera_port)
    directory, record = new_run(args, "live", config, connection, output)
    memory = EgoSphere(*ERP_SIZE, center_on_initial_pan=True)
    reason, status, failure = "max_steps", "completed", None
    attempts = moves = revisits = 0
    yaw_total = pitch_total = 0.0
    final_pose = final_rgb = None
    start = None
    try:
        check_service(**connection)
        inference = dict(connection, **config["generation"], timeout=args.timeout, strict_response=True)
        with camera_factory(args.camera_host, args.camera_user, args.camera_password,
                            port=args.camera_port) as camera:
            moving = False
            try:
                if initial:
                    moving = True
                    camera.move_absolute(*initial)
                    moving = False
                start = perf_counter()
                for step in range(1, args.max_steps + 1):
                    step_dir = directory / f"step-{step:04d}"
                    step_dir.mkdir()
                    info = {"step": step}
                    try:
                        observation, rendered, captured = capture(camera, memory, step_dir, args.revisit_deg)
                        info.update(captured)
                        revisits += captured["revisit"]
                        final_rgb, final_pose = step_dir / "rgb.png", pose_of(observation)
                        if step == 1:
                            config["observed_initial_view"] = {
                                **final_pose, **{field: getattr(observation, field)
                                                for field in ("hfov", "vfov", "width", "height")}}
                        attempts += 1
                        result = infer_action(observation.rgb, rendered, args.target,
                                              pan=observation.pan, tilt=observation.tilt,
                                              hfov=observation.hfov, vfov=observation.vfov, **inference)
                        action = result.action
                        info.update(action=asdict(action) if action else None, raw_response=result.raw_response,
                                    reported_model=result.model, elapsed_seconds=result.elapsed_seconds,
                                    diagnostics=result.diagnostics, usage=result.usage,
                                    validation_error=result.validation_error)
                        print(f"[{step}/{args.max_steps}] PTZ={final_pose} 覆盖={memory.coverage:.2%} "
                              f"推理={result.elapsed_seconds:.2f}s 动作={info['action']} "
                              f"响应={result.raw_response!r}", flush=True)
                        if action is None:
                            reason = "invalid_response"
                            raise ValueError(result.validation_error or "未取得可执行动作")
                        if action.action == "stop":
                            reason = "model_stop"
                            break
                        # Preserve the decision before issuing movement, then record stable readback.
                        write_json(step_dir / "step.json", info)
                        moving = True
                        actual = camera.move_absolute(action.target_pan, action.target_tilt)
                        moving = False
                        moves += 1
                        yaw_total += abs(pan_delta(actual.pan, observation.pan))
                        pitch_total += abs(actual.tilt - observation.tilt)
                        final_pose = asdict(actual)
                        info["ptz_after_move"] = final_pose
                        print(f"[{step}/{args.max_steps}] 到位 PTZ={final_pose}", flush=True)
                    except (Exception, KeyboardInterrupt) as error:
                        info["error"] = error_info(error, connection["api_key"])
                        raise
                    finally:
                        write_json(step_dir / "step.json", info)
                if reason == "max_steps":
                    # Include the view reached by the last permitted Move in final coverage.
                    final_dir = directory / "final"
                    final_dir.mkdir()
                    observation, _, info = capture(camera, memory, final_dir, args.revisit_deg)
                    revisits += info["revisit"]
                    final_rgb, final_pose = final_dir / "rgb.png", pose_of(observation)
                    write_json(final_dir / "observation.json", info)
                    print(f"最终 PTZ={final_pose} 覆盖={memory.coverage:.2%}", flush=True)
            except (Exception, KeyboardInterrupt):
                if moving:
                    try:
                        final_pose = asdict(camera.stop_motion())
                    except (Exception, KeyboardInterrupt) as error:
                        record["stop_motion_error"] = error_info(error, connection["api_key"])
                raise
    except KeyboardInterrupt as error:
        reason, status, failure = "interrupted", "interrupted", error_info(error, connection["api_key"])
    except Exception as error:
        reason = "exception" if reason != "invalid_response" else reason
        status, failure = "failed", error_info(error, connection["api_key"])
    elapsed = perf_counter() - start if start is not None else None
    metrics = {
        "search_steps": attempts, "executed_moves": moves, "yaw_travel_deg": yaw_total,
        "pitch_travel_deg": pitch_total, "total_rotation_deg": yaw_total + pitch_total,
        "search_seconds": elapsed, "observations": len(memory.trajectory), "revisits": revisits,
        "final_coverage": memory.coverage, "model_stopped": reason == "model_stop",
    }
    finish_run(directory, record, status=status, reason=reason, error=failure, final_pose=final_pose,
               final_rgb=str(final_rgb.relative_to(directory)) if final_rgb else None,
               human_confirmed_success=None, metrics=metrics)
    if status == "completed" and final_rgb and not args.no_confirm:
        confirmed = confirm(final_rgb)
        finish_run(directory, record, human_confirmed_success=confirmed)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--target", required=True)
    parser.add_argument("--scene", help="场景和目标布置的固定标识，实机对比时需要")
    parser.add_argument("--initial-pt", type=float, nargs=2, metavar=("PAN", "TILT"))
    parser.add_argument("--max-steps", type=positive_int, default=20)
    parser.add_argument("--revisit-deg", type=float, default=2.0)
    parser.add_argument("--no-confirm", action="store_true")
    parser.add_argument("--camera-host", default=os.getenv("HIK_CAMERA_HOST"))
    parser.add_argument("--camera-port", type=positive_int, default=8000)
    args = parser.parse_args()
    args.camera_user = os.getenv("HIK_CAMERA_USER")
    args.camera_password = os.getenv("HIK_CAMERA_PASSWORD")
    if not (args.camera_host and args.camera_user and args.camera_password):
        parser.error("请设置 HIK_CAMERA_HOST、HIK_CAMERA_USER 和 HIK_CAMERA_PASSWORD")
    if args.camera_port > 65535:
        parser.error("--camera-port 须在 1–65535")
    try:
        status = run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return {"completed": 0, "failed": 1, "interrupted": 130}[status]


if __name__ == "__main__":
    raise SystemExit(main())
