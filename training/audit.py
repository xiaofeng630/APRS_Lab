"""Audit cutoff, dual-image tokens and exact assistant labels with the SFT processor."""

import json
from collections import Counter
from pathlib import Path

from .runtime import inference_args, load_config, register_template, setup_local_runtime


def main():
    setup_local_runtime()
    import torch
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.model import load_tokenizer

    from data_builder.prepare import read_jsonl
    from configs.paths import image_path

    torch.set_num_threads(2)
    register_template()
    config = load_config("lora")
    model_args, data_args, _, _ = inference_args(config)
    data_args.cutoff_len = config["cutoff_len"]
    data_args.train_on_prompt = config["train_on_prompt"]
    module = load_tokenizer(model_args)
    tokenizer = module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    processor = SupervisedDatasetProcessor(template=template, data_args=data_args, **module)
    pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    counts = Counter()
    report = {"cutoff_len": data_args.cutoff_len, "splits": {}}
    for split in ("train", "val", "test"):
        lengths = []
        rows = read_jsonl(Path(config["dataset_dir"]) / f"hos_{split}.jsonl")
        for row in rows:
            user, assistant = (message["value"] for message in row["conversations"])
            ids, labels = processor._encode_data_example(
                [{"role": "user", "content": user}], [{"role": "assistant", "content": assistant}],
                row["system"], "", [str(image_path(name)) for name in row["images"]], [], [],
            )
            expected = tokenizer.encode(assistant + "<|im_end|>", add_special_tokens=False)
            if (len(ids) >= data_args.cutoff_len or len(ids) != len(labels) or ids.count(start) != 2
                    or ids[-len(expected):] != expected
                    or labels != [-100] * (len(ids) - len(expected)) + expected):
                raise ValueError(f"Bad SFT tokenization: {row['trajectory_id']}/{row['step']}")
            image_token_counts = []
            for idx, token in enumerate(ids):
                if token == start:
                    end = idx + 1
                    while end < len(ids) and ids[end] == pad:
                        end += 1
                    image_token_counts.append(end - idx - 1)
            if any(count <= 0 for count in image_token_counts) or sum(image_token_counts) != ids.count(pad):
                raise ValueError(f"Bad image token expansion: {row['trajectory_id']}/{row['step']}")
            counts[tuple(image_token_counts)] += 1
            lengths.append(len(ids))
        report["splits"][split] = {"samples": len(lengths), "sequence_tokens_min": min(lengths),
                                    "sequence_tokens_max": max(lengths)}
        print(split, report["splits"][split], flush=True)
    report["visual_token_counts"] = [{"rgb": rgb, "egosphere": memory, "samples": n}
                                     for (rgb, memory), n in sorted(counts.items())]
    output = Path(config["output_dir"]).parent / "token_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
