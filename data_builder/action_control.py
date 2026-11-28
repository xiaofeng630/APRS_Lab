"""Restore the fixed Action-200 control from the full action training split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from configs.paths import ACTION_CONTROL_INDEX, TRAIN_FILE, image_path
from .teacher import json_line, read_samples

CONTROL_FILE = "action_only_train.jsonl"
CONTROL_NAME = "action_only_train"


def restore_control(output: Path, train_file: Path = TRAIN_FILE) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Use an empty Action-200 output directory: {output}")

    source_dir = train_file.parent
    index = json.loads((source_dir / ACTION_CONTROL_INDEX.name).read_text(encoding="utf-8"))
    if sha256(train_file.read_bytes()).hexdigest() != index["source_sha256"]:
        raise ValueError("Action-200 source manifest fingerprint does not match")
    ids = index["sample_ids"]
    if len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError("Expected 200 distinct Action-200 sample IDs")

    source = read_samples(train_file)
    images = {}
    rows = []
    for sample_id in ids:
        row = source[sample_id].row
        names = []
        for role, name in zip(("rgb", "egosphere"), row["images"]):
            target = image_path(source_dir / name).resolve(strict=True)
            digest = sha256(target.read_bytes()).hexdigest()
            relative = Path("images") / role / f"{digest}.png"
            images.setdefault(relative, target)
            names.append(str(relative))
        rows.append({**row, "images": names, "system": index["system"], "sample_id": sample_id})

    export = "".join(map(json_line, rows)).encode()
    if sha256(export).hexdigest() != index["export_sha256"]:
        raise ValueError("Restored Action-200 rows or image fingerprints do not match")
    registry = json.loads((source_dir / "dataset_info.json").read_text(encoding="utf-8"))
    control = {CONTROL_NAME: {**registry["hos_train"], "file_name": CONTROL_FILE}}
    for relative, target in images.items():
        link = output / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
    (output / CONTROL_FILE).write_bytes(export)
    (output / "dataset_info.json").write_text(json.dumps(control, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        restore_control(args.output.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Action-200 export failed: {error}\n")
