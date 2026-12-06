"""Plan and apply diverse PTZ starts for the flat self-captured sample dataset."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .build_dataset import MIN_VISIBLE_RATIO, camera_config, rgb_jpeg
from .geometry import HFOV, RGB_SIZE, VFOV, box_visibility
from .samples import DEFAULT_SAMPLES, DRAFT, PENDING_INITIAL_VIEW, SAMPLE_NAME, TRAJECTORY, TRAJECTORY_NAME, sample_annotation
from .session import atomic_write, output_lock, write_json

CAMERA = camera_config(HFOV, VFOV, *RGB_SIZE, 1)
BANDS = ((0, 30), (30, 60), (60, 120), (120, 180))
WEIGHTS = np.array([.15, .25, .35, .25])
VERSION = 1


def directions(yaw, pitch):
    yaw, pitch = np.radians(yaw), np.radians(pitch)
    return np.stack((np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)), axis=-1)


def angular_distance(cosine):
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def bearings(yaw, pitch, target):
    yaw, pitch = np.radians(yaw), np.radians(pitch)
    east = np.stack((np.cos(yaw), np.zeros_like(yaw), -np.sin(yaw)), axis=-1)
    north = np.stack((-np.sin(pitch) * np.sin(yaw), np.cos(pitch), -np.sin(pitch) * np.cos(yaw)), axis=-1)
    right, up = east @ target, north @ target
    return np.where(np.hypot(right, up) < 1e-8, np.nan, np.degrees(np.arctan2(right, up)))


def wrap(values):
    return (values + 180) % 360 - 180


def candidate_pool(row, bounds, rng):
    yaw, pitch = row["Box_Theta"], row["Box_Phi"]
    target = directions(yaw, pitch)
    east = directions(yaw + 90, 0)
    north = np.cross(target, east)
    # Sample spherical rings uniformly in solid angle, then enforce legal pitch and 0.1° PT steps.
    rings = []
    for lower, upper in BANDS:
        cosine = rng.uniform(np.cos(np.radians(upper)), np.cos(np.radians(lower)), 160)
        azimuth = rng.uniform(0, 2 * np.pi, cosine.size)
        tangent = np.cos(azimuth[:, None]) * north + np.sin(azimuth[:, None]) * east
        rays = cosine[:, None] * target + np.sqrt(1 - cosine[:, None] ** 2) * tangent
        rings.append(np.column_stack((np.degrees(np.arctan2(rays[:, 0], rays[:, 2])),
                                      np.degrees(np.arcsin(np.clip(rays[:, 1], -1, 1))))))
    legal = np.column_stack((rng.uniform(-180, 180, 200),
                             np.degrees(np.arcsin(rng.uniform(*np.sin(np.radians(bounds)), 200)))))
    # Small, legal perturbations around the target let the STOP subset exercise local adjustments.
    local = np.column_stack((yaw + rng.uniform(-20, 20, 80), pitch + rng.uniform(-12, 12, 80)))
    local = np.vstack((local, [yaw, pitch], [yaw + 180, -pitch]))
    local[:, 1] = local[:, 1].clip(*bounds)
    poses = np.unique(np.round(np.vstack((*rings, legal, local)), 1), axis=0)
    poses[:, 0] = wrap(poses[:, 0]).round(1)
    poses = np.unique(poses[(poses[:, 1] >= bounds[0]) & (poses[:, 1] <= bounds[1])], axis=0)
    rays = directions(*poses.T)
    distance = angular_distance(rays @ target)
    return poses, rays, distance, bearings(*poses.T, target)


def rank_candidates(rays, bearing, history, rng):
    score = rng.uniform(0, .24, len(rays))
    if history:
        ray, angles = zip(*history)
        separation = angular_distance(rays @ np.array(ray).T).min(axis=1)
        score += .65 * np.minimum(separation / 50, 1)
        known = np.asarray([angle for angle in angles if np.isfinite(angle)])
        if known.size:
            # Circular bearing differences compare the relative direction of the next move.
            difference = np.abs(wrap(bearing[:, None] - known)).min(axis=1)
            score += .35 * np.nan_to_num(np.minimum(difference / 65, 1))
    return score


def allocate_quota(total):
    raw = total * WEIGHTS
    quota = raw.astype(int)
    for index in np.argsort(-(raw - quota), kind="stable")[:total - quota.sum()]:
        quota[index] += 1
    return quota


def trajectory_protection(folder):
    for name in (TRAJECTORY, DRAFT):
        candidate = folder / name
        if candidate.is_symlink():
            return "unreadable_trajectory"
        if candidate.exists():
            return "existing_trajectory"
    root = folder / "trajectories"
    if root.is_symlink():
        return "unreadable_trajectory"
    try:
        folders = list(root.iterdir())
    except FileNotFoundError:
        return None
    except OSError:
        return "unreadable_trajectory"
    for candidate in folders:
        if not TRAJECTORY_NAME.fullmatch(candidate.name):
            continue
        if candidate.is_symlink():
            return "unreadable_trajectory"
        try:
            doc = read_json(candidate / "trajectory.json")
            if doc["status"] == "draft" or (doc["status"] == "saved" and doc["steps"]):
                return "existing_trajectory"
        except FileNotFoundError:
            # The annotator may have created the directory before its first atomic save.
            if not candidate.is_dir():
                return "unreadable_trajectory"
        except (OSError, KeyError, TypeError, ValueError):
            return "unreadable_trajectory"
    return None


def target_hash(row):
    target = {k: v for k, v in row.items() if k not in ("Pt_Theta", "Pt_Phi")}
    return sha256(json.dumps(target, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def make_plan(samples, settings):
    rng = np.random.default_rng(settings["seed"])
    groups, skipped, rows = defaultdict(list), {}, {}
    for name, folder in samples.items():
        reason = trajectory_protection(folder)
        if reason:
            skipped[name] = reason
            continue
        try:
            row = rows[name] = sample_annotation(folder, allow_pending=True)
        except (OSError, ValueError, KeyError, TypeError) as error:
            skipped[name] = f"invalid_sample: {error}"
            continue
        groups[row["source_sha256"]].append(name)
    quota = allocate_quota(len(rows))
    remaining = quota.copy()
    stop_left = min(round(len(rows) * settings["stop_fraction"]), int(remaining[0]))
    history, selected = defaultdict(list), {}
    bounds = settings["pitch_bounds_deg"]

    # Interleave source panoramas, so early assignments and the small STOP quota are spread out.
    queues = [list(rng.permutation(names)) for names in groups.values()]
    order = [str(queues[i][layer]) for layer in range(max(map(len, queues), default=0))
             for i in rng.permutation(len(queues)) if layer < len(queues[i])]

    def choose(name, require_stop):
        row = rows[name]
        group = history[row["source_sha256"]]
        poses, rays, distance, bearing = candidate_pool(row, bounds, rng)
        indices = np.searchsorted([upper for _, upper in BANDS[:-1]], distance, side="right")
        scores = rank_candidates(rays, bearing, group, rng)
        if require_stop:
            bands = [0]
        else:
            # Prefer deficits across the whole dataset. Exhausted bands are a fallback.
            priority = remaining / np.maximum(quota, 1) + rng.uniform(0, .12, len(BANDS))
            bands = np.argsort(-(priority - 2 * (remaining <= 0)))
        for band in bands:
            allowed = np.flatnonzero(indices == band)
            if require_stop:
                allowed = allowed[distance[allowed] <= 24]
            for i in allowed[np.argsort(-scores[allowed])]:
                yaw, pitch = map(float, poses[i])
                ratio = box_visibility(row, yaw, pitch)
                if (ratio >= MIN_VISIBLE_RATIO) != require_stop:
                    continue
                group.append((rays[i], bearing[i]))
                remaining[band] -= 1
                return {"source_sha256": row["source_sha256"], "target_sha256": target_hash(row),
                        "initial_yaw_deg": yaw, "initial_pitch_deg": pitch,
                        "initial_target_angle_deg": float(distance[i]), "distance_band": int(band),
                        "visible_ratio_at_initial": ratio,
                        "initial_target_delta_yaw_deg": float(wrap(row["Box_Theta"] - yaw)),
                        "initial_target_delta_pitch_deg": row["Box_Phi"] - pitch,
                        "initial_target_bearing_deg": float(bearing[i]) if np.isfinite(bearing[i]) else None}
        return None

    for name in order:
        if stop_left <= 0:
            break
        assignment = choose(name, True)
        if assignment:
            selected[name] = assignment
            stop_left -= 1
    for name in order:
        if name not in selected:
            assignment = choose(name, False)
            if assignment:
                selected[name] = assignment
            else:
                skipped[name] = "no_sampled_pose_within_visibility_budget"
    return {"settings": settings, "samples": list(samples), "target_counts": quota.tolist(),
            "assignments": dict(sorted(selected.items())), "skipped": skipped}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return sha256(data).hexdigest()


def checked_jpeg(payload, meta):
    with Image.open(BytesIO(payload)) as image:
        if image.format != "JPEG" or image.size != RGB_SIZE or image.mode != "RGB":
            raise ValueError("新初始视角 JPEG 的格式、尺寸或色彩模式无效")
        image.load()
    if digest(payload) != meta["initial_view"]["jpeg_sha256"]:
        raise ValueError("初始视角图像与元数据的 SHA-256 不一致")


def apply_assignment(sample, assignment, plan_id, settings):
    meta_path = sample / "meta.json"
    rgb_path = sample / "initial_rgb.jpg"
    pending = sample / PENDING_INITIAL_VIEW
    row = sample_annotation(sample, allow_pending=True)
    if target_hash(row) != assignment["target_sha256"]:
        raise ValueError("目标或全景来源已变化，需重新规划")
    if pending.is_symlink() or meta_path.is_symlink() or rgb_path.is_symlink():
        raise ValueError("初始视角目标或恢复目录不能是符号链接")
    previous = read_json(meta_path)
    yaw, pitch = assignment["initial_yaw_deg"], assignment["initial_pitch_deg"]
    lo, hi = settings["pitch_bounds_deg"]
    if not (-180 <= yaw < 180 and lo <= pitch <= hi and round(yaw, 1) == yaw and round(pitch, 1) == pitch):
        raise ValueError("计划中的初始姿态超出云台范围或精度")
    fields = {k: v for k, v in assignment.items() if k.startswith("initial_") or k == "visible_ratio_at_initial"}
    if not pending.exists():
        if (previous.get("initial_view", {}).get("plan_sha256") == plan_id
                and all(previous.get(k) == v for k, v in fields.items())):
            checked_jpeg(rgb_path.read_bytes(), previous)
            return "already_applied"
        if box_visibility(row, yaw, pitch) != assignment["visible_ratio_at_initial"]:
            raise ValueError("初始 BBox 可见比例与计划不一致")
        with Image.open(sample / "panorama.png") as image:
            if image.size != (row["Img_W"], row["Img_H"]):
                raise ValueError("完整全景图尺寸与样本元数据不一致")
            payload = rgb_jpeg(np.asarray(image.convert("RGB")), yaw, pitch, CAMERA)
        new = {**previous, **fields, "initial_view": {
            "version": VERSION, "seed": settings["seed"], "plan_sha256": plan_id,
            "distance_band_deg": BANDS[assignment["distance_band"]], "jpeg_sha256": digest(payload)}}
        checked_jpeg(payload, new)
        with TemporaryDirectory(prefix=".initial-view-stage-", dir=sample) as tmp:
            stage = Path(tmp)
            atomic_write(stage / rgb_path.name, payload)
            write_json(stage / meta_path.name, new)
            stage.rename(pending)
    staged = read_json(pending / meta_path.name)
    if staged["initial_view"]["plan_sha256"] != plan_id:
        raise ValueError("发现另一份计划的中断记录，请先续跑原计划")
    if (any(staged.get(k) != v for k, v in fields.items()) or
            any(staged.get(k) != v for k, v in previous.items() if k not in fields and k != "initial_view")):
        raise ValueError("恢复记录与样本元数据不一致")
    payload = (pending / rgb_path.name).read_bytes()
    checked_jpeg(payload, staged)
    # Keep recovery bytes until both files have been atomically replaced and rechecked.
    atomic_write(rgb_path, payload)
    write_json(meta_path, staged)
    committed = read_json(meta_path)
    checked_jpeg(rgb_path.read_bytes(), committed)
    if committed != staged:
        raise ValueError("已写入的初始元数据与验证记录不一致")
    with TemporaryDirectory(prefix=".initial-view-cleanup-", dir=sample) as tmp:
        pending.rename(Path(tmp) / "committed")
    return "applied"


def distribution(values, edges):
    valid = [value for value in values if value is not None]
    counts, _ = np.histogram(valid, bins=edges)
    return {"edges": edges, "counts": counts.tolist(), "undefined": len(values) - len(valid),
            "min": min(valid, default=None), "max": max(valid, default=None)}


def statistics(plan):
    items = list(plan["assignments"].values())
    def values(field):
        return [item[field] for item in items]
    groups = defaultdict(list)
    for item in items:
        groups[item["source_sha256"]].append(item)
    pairs, exact, close = 0, 0, 0
    for group in groups.values():
        rays = directions([x["initial_yaw_deg"] for x in group], [x["initial_pitch_deg"] for x in group])
        dist = angular_distance((rays @ rays.T)[np.triu_indices(len(group), 1)])
        pairs += len(dist)
        exact += int(np.count_nonzero(dist < 1e-5))
        close += int(np.count_nonzero(dist < 10))
    return {"source_panoramas": len(groups), "planned_samples": len(items),
            "distance_bands_deg": BANDS, "difficulty_target_counts": plan["target_counts"],
            "difficulty_counts": [int(x) for x in np.bincount(values("distance_band"), minlength=4)],
            "initial_yaw_deg": distribution(values("initial_yaw_deg"), list(range(-180, 181, 45))),
            "initial_pitch_deg": distribution(values("initial_pitch_deg"), list(range(-90, 91, 30))),
            "relative_yaw_deg": distribution(values("initial_target_delta_yaw_deg"), list(range(-180, 181, 45))),
            "relative_pitch_deg": distribution(values("initial_target_delta_pitch_deg"), list(range(-180, 181, 45))),
            "relative_bearing_deg": distribution(values("initial_target_bearing_deg"), list(range(-180, 181, 45))),
            "visible_ratio_at_initial": distribution(values("visible_ratio_at_initial"), [0, .000001, .25, .5, .8, 1]),
            "initial_stop_count": sum(x >= MIN_VISIBLE_RATIO for x in values("visible_ratio_at_initial")),
            "within_scene_pairs": pairs, "identical_initial_pairs": exact, "initial_pairs_under_10_deg": close}


def run(args):
    dataset = args.dataset.resolve(strict=True)
    output = (args.report_dir or dataset.parent / "initial_views").resolve()
    if output.is_relative_to(dataset):
        raise ValueError("计划与报告目录须位于样本树之外")
    samples = {p.name: p for p in sorted(dataset.iterdir())
               if SAMPLE_NAME.fullmatch(p.name) and p.is_dir() and not p.is_symlink()}
    if not samples or (args.sample and args.sample not in samples):
        raise ValueError("未找到所选样本")
    settings = {"version": VERSION, "dataset": str(dataset), "seed": args.seed,
                "pitch_bounds_deg": [args.pitch_min, args.pitch_max], "stop_fraction": args.stop_fraction}
    with output_lock(output), (nullcontext() if args.dry_run else output_lock(dataset)):
        path = output / "plan.json"
        if path.is_file():
            plan = read_json(path)
            if plan["settings"] != settings or plan["samples"] != list(samples):
                raise ValueError("报告目录含有不同输入或参数的计划，请使用新的 --report-dir")
        else:
            plan = make_plan(samples, settings)
            write_json(path, plan)
        plan_id = digest(path.read_bytes())
        report_path = output / ("dry_run.json" if args.dry_run else "report.json")
        results = read_json(report_path)["results"] if report_path.exists() else {}
        report = {"dry_run": args.dry_run, "settings": settings, "plan_sha256": plan_id,
                  "statistics": statistics(plan), "skipped_in_plan": plan["skipped"], "results": results}
        if not args.dry_run:
            names = [args.sample] if args.sample else plan["samples"]
            for name in names:
                sample = samples[name]
                reason = trajectory_protection(sample)
                try:
                    if reason or name in plan["skipped"]:
                        status = {"status": "skipped", "reason": reason or plan["skipped"][name]}
                    else:
                        status = {"status": apply_assignment(sample, plan["assignments"][name], plan_id, settings)}
                except (OSError, ValueError, KeyError, TypeError) as error:
                    status = {"status": "failed", "reason": str(error)}
                results[name] = status
                report["result_counts"] = dict(Counter(row["status"] for row in results.values()))
                write_json(report_path, report)
                print(f"{name} {status['status']} {status.get('reason', '')}", flush=True)
        report["result_counts"] = dict(Counter(row["status"] for row in results.values()))
        if not args.dry_run:
            applied = {name: plan["assignments"][name] for name, row in results.items()
                       if row["status"] in ("applied", "already_applied")}
            report["applied_statistics"] = statistics({**plan, "assignments": applied})
        write_json(report_path, report)
    print(report_path)
    return int(any(row["status"] == "failed" for row in results.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(DEFAULT_SAMPLES))
    parser.add_argument("--report-dir", type=Path, help="保存计划和报告，默认写入样本目录的同级 initial_views")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="只生成全局计划与统计")
    parser.add_argument("--sample", help="仅应用指定样本，例如 sample_000001")
    parser.add_argument("--pitch-min", type=float, default=-90.)
    parser.add_argument("--pitch-max", type=float, default=90.)
    parser.add_argument("--stop-fraction", type=float, default=.05, help="初始可见率达到 80%% 的比例目标")
    args = parser.parse_args()
    if not (args.seed >= 0 and -90 <= args.pitch_min <= args.pitch_max <= 90
            and math.ceil(args.pitch_min * 10) <= math.floor(args.pitch_max * 10)
            and 0 <= args.stop_fraction <= 1):
        parser.error("需要非负随机种子、允许 0.1° 云台步进的俯仰范围及有效的 STOP 比例")
    try:
        return run(args)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
