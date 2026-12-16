"""Verify an APRS SmallFOV adapter after the training process has exited."""

import argparse
import json
import os
from pathlib import Path

from .runtime import (
    APRS_SMALL_FOV_CONFIG,
    APRS_SMALL_FOV_EXPERIMENTS,
    EXP015_CONFIG,
    inference_args,
    load_config,
    register_template,
    setup_local_runtime,
)


def check_forward(config, model, processor):
    import torch
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor

    dataset = Path(config["dataset_dir"])
    with (dataset / "train.jsonl").open(encoding="utf-8") as stream:
        row = json.loads(next(stream))
    images = [str(dataset / image) for image in row["images"]]
    user, assistant = (message["value"] for message in row["conversations"])
    register_template()
    _, data_args, _, _ = inference_args(config)
    data_args.cutoff_len = config["cutoff_len"]
    data_args.train_on_prompt = False
    processor.image_max_pixels = config["image_max_pixels"]
    processor.image_min_pixels = config["image_min_pixels"]
    tokenizer = processor.tokenizer
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    encoder = SupervisedDatasetProcessor(template=template, data_args=data_args,
                                         tokenizer=tokenizer, processor=processor)
    ids, labels = encoder._encode_data_example(
        [{"role": "user", "content": user}], [{"role": "assistant", "content": assistant}],
        row["system"], "", images, [], [],
    )
    prompt = ids[:next(index for index, label in enumerate(labels) if label != -100)]
    inputs = template.mm_plugin.get_mm_inputs(images, [], [], [2], [0], [0], [prompt], processor)
    if len(inputs["image_grid_thw"]) != 2 or len(ids) >= config["cutoff_len"]:
        raise RuntimeError("Expected two images and a prompt below the training token limit.")
    inputs["input_ids"] = torch.tensor([prompt])
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    model.eval()
    with torch.inference_mode():
        logits = model(**{name: tensor.to(model.device) for name, tensor in inputs.items()},
                       use_cache=False, logits_to_keep=1).logits
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite logits after loading the saved adapter.")
    return {"dual_image_forward_verified": True, "sample_id": row["sample_id"],
            "forward_prompt_tokens": len(prompt)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--config", choices=APRS_SMALL_FOV_EXPERIMENTS, default=APRS_SMALL_FOV_CONFIG)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    setup_local_runtime()
    from .exp001 import complete_checkpoint, verify_saved_adapter, write_json

    adapter = args.adapter.resolve(strict=True)
    report = {}
    if args.smoke:
        path = adapter / "smoke_report.json"
        report = json.loads(path.read_text())
        continued = args.config == EXP015_CONFIG
        expected_steps = 5 if continued else 2
        if (report["status"] != "training_passed" or report["training_pid"] == os.getpid()
                or report["optimizer_steps"] != expected_steps
                or (not continued and not all(complete_checkpoint(adapter / f"checkpoint-{step}") for step in (1, 2)))):
            raise RuntimeError("Expected a finished smoke run from a separate training process.")
    else:
        path = adapter.parent / "adapter_verification.json"
    config = load_config(args.config)
    report["verification_pid"] = os.getpid()
    try:
        report.update(verify_saved_adapter(
            config, adapter, forward_check=lambda model, processor: check_forward(config, model, processor)))
    except Exception as error:
        report.update(status="failed", failed_stage="fresh_process_adapter_verification",
                      error=f"{type(error).__name__}: {error}")
        write_json(path, report)
        raise
    report["status"] = "passed"
    write_json(path, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
