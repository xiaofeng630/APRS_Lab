"""Resolve relocated datasets at read time while preserving recorded paths."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY_RAW_ROOT = Path("/home/xiaofeng/datasets/hos-sft")
LEGACY_TRAIN_FILE = Path("/home/xiaofeng/workspace/APRS_SFT/data/hos_train.jsonl")
RAW_ROOT = Path(os.getenv("APRS_HOS_ROOT", ROOT / "datasets/raw/hos-sft")).resolve()
TRAIN_FILE = ROOT / "datasets/sft/hos_train.jsonl"
TOKENIZER_FILE = Path(os.getenv("APRS_TOKENIZER_FILE",
                               "/home/xiaofeng/models/Qwen3-VL-2B-Instruct/tokenizer.json"))


def image_path(name: str | Path, *, raw_root: Path = RAW_ROOT) -> Path:
    path = Path(name)
    if path.is_relative_to(LEGACY_RAW_ROOT):
        return raw_root / path.relative_to(LEGACY_RAW_ROOT)
    return path
