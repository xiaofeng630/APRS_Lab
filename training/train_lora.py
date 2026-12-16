"""Train language LoRA adapters on the unquantized BF16 Qwen3-VL base."""

import os

from .runtime import (
    APRS_SPATIAL_SFT_CONFIG,
    LORA_200_CONFIGS,
    LORA_EXPERIMENTS,
    check_bf16_base,
    setup_local_runtime,
)


def inspect_base(model):
    check_bf16_base(model)
    return {"base_precision": "bf16", "quantized": False}


if __name__ == "__main__":
    # Match the existing SmallFOV launch commands before torch is imported.
    # Leave either allocator environment variable under the caller's control.
    if not any(name in os.environ for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")):
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    setup_local_runtime()
    from .training_common import run_training

    run_training(
        "lora", entrypoint="training.train_lora", inspect_base=inspect_base,
        extra_configs=(*LORA_200_CONFIGS, *LORA_EXPERIMENTS, APRS_SPATIAL_SFT_CONFIG),
    )
