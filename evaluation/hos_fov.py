"""Run and resume the six paired HOS FOV offline evaluations."""

import argparse
import json
from argparse import Namespace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

from PIL import Image

from configs.paths import LEGACY_RAW_ROOT
from . import new_run_dir
from .offline import load_split, run

MODELS = ("base4b", "exp006", "exp007")
VIEWS = ("LargeFOV", "SmallFOV")


def datasets(root):
    result, labels = {}, []
    for view, rgb_size in zip(VIEWS, ((960, 720), (960, 540)), strict=True):
        directory = root / f"HOS_SFT_{view}"
        samples, manifest, _ = load_split(directory, "test", None)
        if len({row["sample_id"] for row in samples}) != len(samples) or len(samples) != 231:
            raise ValueError(f"Expected 231 unique sample IDs in {manifest}")
        for row in samples:
            for name, size in zip(row["images"], (rgb_size, (1920, 960)), strict=True):
                with Image.open(directory / name) as image:
                    if image.size != size:
                        raise ValueError(f"Unexpected {view} image size for {name}: {image.size}")
        labels.append([{k: v for k, v in row.items() if k != "images"} for row in samples])
        result[view] = directory
    if labels[0] != labels[1]:
        raise ValueError("Large and small FOV test samples do not match")
    return result


def group_dir(suite, phase, view, model):
    matches = list((suite / phase / view / model / "offline").glob("*/summary.json"))
    if len(matches) > 1:
        raise ValueError(f"Multiple runs for {phase}/{view}/{model}")
    return matches[0].parent if matches else None


def evaluate(suite, root, url, revisions):
    sources = datasets(root)
    for phase, limit in (("quick", 3), ("full", None)):
        for view, directory in sources.items():
            for model in MODELS:
                if run(Namespace(
                    model=model, served_model=None, base_url=url, backend="local",
                    model_revision=revisions[model], max_tokens=64, temperature=0.0, top_p=1.0, timeout=120,
                    split="test", limit=limit, dataset_dir=directory,
                    resume=group_dir(suite, phase, view, model), retry_service_errors=True,
                ), output=suite / phase / view) != "completed":
                    raise RuntimeError(f"{phase}/{view}/{model} interrupted or failed; resume the suite")
                if phase == "quick":
                    result = group_dir(suite, phase, view, model)
                    rows = [json.loads(line) for line in (result / "predictions.jsonl").read_text().splitlines()]
                    if len(rows) != 3 or not all(row["diagnostics"]["response_accepted"] for row in rows):
                        raise RuntimeError(f"Quick evaluation did not return three complete responses: {result}")
                    if not any(row["json_action"] is not None for row in rows):
                        raise RuntimeError(f"Quick evaluation did not return an action JSON: {result}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument("--output-parent", type=Path)
    location.add_argument("--resume", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=LEGACY_RAW_ROOT.parent)
    parser.add_argument("--base-url", default="http://127.0.0.1:9016/v1")
    parser.add_argument("--revisions", type=Path, required=True, help="JSON mapping from model alias to revision")
    args = parser.parse_args()
    suite = args.resume.resolve(strict=True) if args.resume else new_run_dir(args.output_parent.resolve())
    with (suite / ".suite.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        evaluate(suite, args.dataset_root.resolve(), args.base_url, json.loads(args.revisions.read_bytes()))


if __name__ == "__main__":
    main()
