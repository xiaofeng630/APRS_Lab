"""Resolve relocated datasets at read time while preserving recorded paths."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
ACTION_DIR = DATASETS / "action_sft"
ACTION_CONTROL_INDEX = ACTION_DIR / "action_200.json"
SPATIAL_DIR = DATASETS / "spatial_sft"
CONVERSION_DIR = ACTION_DIR / "sft_dataset"
LEGACY_RAW_ROOT = Path("/home/xiaofeng/datasets/hos-sft")
LEGACY_TRAIN_FILE = Path("/home/xiaofeng/workspace/APRS_SFT/data/hos_train.jsonl")
RAW_ROOT = Path(os.getenv("APRS_HOS_ROOT", DATASETS / "raw/hos-sft")).resolve()
TRAIN_FILE = ACTION_DIR / "hos_train.jsonl"
TOKENIZER_FILE = Path(os.getenv("APRS_TOKENIZER_FILE",
                               "/home/xiaofeng/models/Qwen3-VL-2B-Instruct/tokenizer.json"))


def image_path(name: str | Path, *, raw_root: Path = RAW_ROOT) -> Path:
    path = Path(name)
    for old_root in (LEGACY_RAW_ROOT, DATASETS / "raw/hos-sft"):
        if path.is_relative_to(old_root):
            relative = path.relative_to(old_root)
            if relative.parts and relative.parts[0] == "sft_dataset":
                return CONVERSION_DIR / Path(*relative.parts[1:])
            return raw_root / relative
    return path
