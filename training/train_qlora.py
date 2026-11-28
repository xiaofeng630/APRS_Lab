"""Train language LoRA adapters on the 4-bit NF4 Qwen3-VL base."""

from .runtime import setup_local_runtime


def inspect_base(model):
    from bitsandbytes.nn import Linear4bit

    linears = [name for name, module in model.named_modules() if isinstance(module, Linear4bit)]
    counts = {"language": sum(".language_model." in name for name in linears),
              "vision_and_projector": sum(".visual." in name for name in linears)}
    if not counts["language"]:
        raise RuntimeError("Expected 4-bit linears in the language model.")
    return {"base_precision": "nf4", "quantized": True, "linears_4bit": counts}


if __name__ == "__main__":
    setup_local_runtime()
    from .training_common import run_training

    run_training("qlora", entrypoint="training.train_qlora", inspect_base=inspect_base)
