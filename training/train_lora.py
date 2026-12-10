"""Train language LoRA adapters on the unquantized BF16 Qwen3-VL base."""

from .runtime import HOS_FOV_LORA_CONFIGS, LORA_EXPERIMENTS, LORA_200_CONFIGS, check_bf16_base, setup_local_runtime


def inspect_base(model):
    check_bf16_base(model)
    return {"base_precision": "bf16", "quantized": False}


if __name__ == "__main__":
    setup_local_runtime()
    from .training_common import run_training

    run_training(
        "lora", entrypoint="training.train_lora", inspect_base=inspect_base,
        extra_configs=(*LORA_200_CONFIGS, *LORA_EXPERIMENTS, *HOS_FOV_LORA_CONFIGS),
    )
