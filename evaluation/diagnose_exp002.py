"""Read-only EXP002 diagnosis. Prepare once, then run each inference backend separately."""

import argparse
import base64
import json
import re
from collections import Counter
from hashlib import file_digest, sha256
from io import BytesIO
from math import prod
from pathlib import Path

import numpy as np
from PIL import Image

from configs.paths import ACTION_DIR, ROOT, image_path
from models.actions import parse_action
from models.inference import SYSTEM_PROMPT, build_messages
from training.exp001 import SPLIT_SIZES
from training.runtime import (
    inference_args,
    load_config,
    register_template,
    setup_local_runtime,
)
from training.train_full import CONFIG_NAME

from . import CHAT_TEMPLATE, add_model_args, inference_settings, write_json
from .offline import USER_PREFIX

EXPERIMENT = ROOT / "outputs/training/EXP002_qwen3vl2b_hos_full"
GENERATION = {"max_tokens": 64, "temperature": 0.0, "top_p": 1.0}
ACTIONS = ("move", "stop")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sample_key(row):
    return row["trajectory_id"], row["step"]


def image_bytes(row, folder):
    paths = [image_path(name) if Path(name).is_absolute() else folder / name for name in row["images"]]
    return [path.read_bytes() for path in paths]


def raw_reply(row):
    try:
        return json.loads(row["raw_response"])["choices"][0]["message"]["content"]
    except (TypeError, ValueError, KeyError, IndexError):
        return None


def distribution(rows):
    moves = [row["expected"] for row in rows if row["expected"]["action"] == "move"]
    pairs = Counter((action["delta_theta"], action["delta_phi"]) for action in moves)
    counts = {"move": len(moves), "stop": len(rows) - len(moves)}
    return {"samples": len(rows), "counts": counts, "fractions": {k: v / len(rows) for k, v in counts.items()},
            "theta": dict(sorted(Counter(action["delta_theta"] for action in moves).items())),
            "phi": dict(sorted(Counter(action["delta_phi"] for action in moves).items())),
            "joint_angles": [{"theta": theta, "phi": phi, "count": count}
                             for (theta, phi), count in sorted(pairs.items())]}


def representative_rows(rows, historical):
    selected, scenes = [], set()
    for label in ACTIONS * 5:
        candidates = [row for row in rows if row["expected"]["action"] == label and row not in selected]
        row = min(candidates, key=lambda item: (item["scene_id"] in scenes, sample_key(item) not in historical,
                                                sample_key(item)))
        selected.append(row)
        scenes.add(row["scene_id"])
    return selected


def prepare(args):
    summaries, historical, selection, manifests, splits = [], {}, [], {}, {}
    directory = args.dataset_dir.resolve()
    registry = json.loads((directory / "dataset_info.json").read_text())
    for split, expected_size in SPLIT_SIZES.items():
        path = directory / registry[f"hos_{split}"]["file_name"]
        manifests[split] = sha256(path.read_bytes()).hexdigest()
        rows = read_rows(path)
        if len(rows) != expected_size:
            raise ValueError(f"Expected {expected_size} rows in {path}, found {len(rows)}.")
        for row in rows:
            user, reply = row["conversations"]
            if (row["system"] != SYSTEM_PROMPT or user["from"] != "human" or reply["from"] != "gpt"
                    or not user["value"].startswith(USER_PREFIX) or len(row["images"]) != 2):
                raise ValueError(f"Unexpected SFT row {sample_key(row)}")
            row.update(split=split, target=user["value"][len(USER_PREFIX):], expected=parse_action(reply["value"]))
        splits[split] = rows

    for path in args.historical:
        summary = json.loads(path.with_name("summary.json").read_text())
        config = summary["evaluation_config"]
        if config["manifest_sha256"] != manifests[config["split"]]:
            raise ValueError(f"Historical manifest mismatch for {path}")
        if config["split"] == "train":
            raise ValueError(f"Expected an archived offline validation or test run: {path}")
        rows = read_rows(path)
        summaries.append({"file": str(path), "status": summary["status"], "model": summary["served_model"],
                          "generation": config["generation"], "reported_template_sha256": config["chat_template_sha256"],
                          "rows": len(rows), "expert": Counter(row["expected"]["action"] for row in rows),
                          "raw_content": Counter(str(raw_reply(row)) for row in rows),
                          "parse_disagreements": sum(parse_reply(raw_reply(row)) != row.get("json_action")
                                                     for row in rows)})
        if config["split"] == "test":
            for row in rows:
                historical[sample_key(row)] = row

    for split in ("train", "test"):
        for row in representative_rows(splits[split], historical if split == "test" else {}):
            data = image_bytes(row, directory)
            row["image_sha256"] = [sha256(image).hexdigest() for image in data]
            old = historical.get(sample_key(row)) if split == "test" else None
            if old is not None and old.get("image_sha256") == row["image_sha256"]:
                row["historical_vllm"] = {"content": raw_reply(old), "usage": old.get("usage"),
                                          "reported_model": old.get("reported_model")}
            selection.append(row)

    args.directory.mkdir(parents=True, exist_ok=False)
    write_json(args.directory / "selection.json", {"dataset_dir": str(directory), "manifests": manifests,
                                                   "samples": selection})
    write_json(args.directory / "dataset.json", {split: distribution(rows) for split, rows in splits.items()})
    write_json(args.directory / "historical.json", summaries)


def checked_images(row, folder):
    data = image_bytes(row, folder)
    if [sha256(image).hexdigest() for image in data] != row["image_sha256"]:
        raise ValueError(f"Input images changed for {sample_key(row)}")
    return data


def rgb(data):
    with Image.open(BytesIO(data)) as image:
        return np.array(image.convert("RGB"))


def request_messages(row, data):
    return build_messages(*(rgb(image) for image in data), row["target"])


def image_tokens(tokenizer, ids):
    image_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vision_start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    counts = []
    for i, token in enumerate(ids):
        if token == vision_start:
            end = i + 1
            while end < len(ids) and ids[end] == image_id:
                end += 1
            counts.append(end - i - 1)
    return counts


def compare_ids(actual, expected):
    first = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), min(len(actual), len(expected)))
    return {"equal": actual == expected, "tokens": len(actual),
            "first_difference": None if actual == expected else first}


def expand_images(text, counts):
    marker = "<|image_pad|>"
    parts = text.split(marker)
    if len(parts) != len(counts) + 1:
        raise ValueError(f"Expected {len(counts)} rendered image placeholders, got {len(parts) - 1}.")
    return "".join(part + marker * count for part, count in zip(parts, [*counts, 0]))


def action_branch(tokenizer, expert):
    # The first unequal token must encode the action value itself in both continuations.
    label = parse_action(expert)["action"]
    alternatives = {name: tokenizer.encode(expert.replace(f'"{label}"', f'"{name}"', 1),
                                          add_special_tokens=False) for name in ACTIONS}
    move, stop = alternatives.values()
    index = next(i for i, (a, b) in enumerate(zip(move, stop)) if a != b)
    tokens = {name: ids[index] for name, ids in alternatives.items()}
    if any(tokenizer.decode([token]).strip() != name for name, token in tokens.items()):
        raise ValueError(f"Unexpected action token boundary: {tokens}")
    return index, tokens


def model_metadata(model_dir, base_dir, tokenizer, processor):
    from safetensors import safe_open

    from training.exp002 import model_files

    files = model_files(model_dir)
    counts, elements = Counter(), Counter()
    for shard in sorted(name for name in files if name.endswith(".safetensors")):
        with safe_open(model_dir / shard, framework="pt") as weights:
            keys = weights.keys()
            for key in keys:
                tensor = weights.get_slice(key)
                counts[tensor.get_dtype()] += 1
                elements[tensor.get_dtype()] += prod(tensor.get_shape())
    record = {"model_dir": str(model_dir), "model_files": sorted(files), "tensor_counts": counts,
              "tensor_elements": elements, "tokenizer": type(tokenizer).__name__, "processor": type(processor).__name__,
              "config_sha256": sha256((model_dir / "config.json").read_bytes()).hexdigest(),
              "tokenizer_sha256": sha256((model_dir / "tokenizer.json").read_bytes()).hexdigest(),
              "image_processor": processor.image_processor.to_dict(),
              "special_tokens": {token: tokenizer.convert_tokens_to_ids(token) for token in
                                 ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>",
                                  "<|vision_end|>", "<|image_pad|>", "<|video_pad|>")},
              "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
              "generation_config": json.loads((model_dir / "generation_config.json").read_text())}
    if base_dir:
        base, final = (json.loads((path / "tokenizer.json").read_text()) for path in (base_dir, model_dir))
        record["tokenizer_components_equal_to_base"] = {key: final[key] == base.get(key) for key in final}
        base_bpe, final_bpe = base["model"], final["model"]
        record["bpe_vocab_equal_to_base"] = final_bpe["vocab"] == base_bpe["vocab"]
        # Tokenizers versions serialize the same ranked pair as a string or a two-item array.
        base_merges, final_merges = ([pair.split(" ", 1) if isinstance(pair, str) else pair for pair in bpe["merges"]]
                                     for bpe in (base_bpe, final_bpe))
        record["bpe_merges_equal_to_base"] = base_merges == final_merges
    return record


def transformers_run(args, selection, destination):
    setup_local_runtime()
    import torch
    import yaml
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.model import load_tokenizer
    from transformers import (
        AutoModelForImageTextToText,
        AutoTokenizer,
        GenerationConfig,
    )

    torch.set_num_threads(args.threads)
    source_config = yaml.safe_load(args.training_config.read_text()) if args.training_config else load_config(CONFIG_NAME)
    config = {**source_config, "model_name_or_path": str(args.model_path.resolve())}
    register_template()
    model_args, data_args, _, _ = inference_args(config)
    data_args.cutoff_len = config["cutoff_len"]
    data_args.train_on_prompt = config["train_on_prompt"]
    module = load_tokenizer(model_args)
    tokenizer, processor = module["tokenizer"], module["processor"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    encoder = SupervisedDatasetProcessor(template=template, data_args=data_args, **module)
    patched = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, fix_mistral_regex=True)
    base = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True) if args.base_model else None
    metadata = model_metadata(args.model_path, args.base_model, tokenizer, processor)
    metadata.update(training_input_config={key: config[key] for key in
                                           ("template", "image_min_pixels", "image_max_pixels", "cutoff_len",
                                            "train_on_prompt", "flash_attn")},
                    device=args.device, dtype=args.dtype, generation=GENERATION)
    metadata_file = args.directory / ("inputs-model.json" if args.inputs_only else "model.json")
    if args.fingerprint:
        metadata["weights_sha256"] = {}
        for name in metadata["model_files"]:
            if name.endswith(".safetensors"):
                with (args.model_path / name).open("rb") as stream:
                    metadata["weights_sha256"][name] = file_digest(stream, "sha256").hexdigest()
    write_json(metadata_file, metadata)

    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    if not args.inputs_only:
        model, loading = AutoModelForImageTextToText.from_pretrained(
            args.model_path, device_map={"": device}, dtype=dtype, attn_implementation=config["flash_attn"],
            local_files_only=True, output_loading_info=True,
        )
        if any(loading.values()):
            raise RuntimeError(f"Final model load is incomplete: {loading}")
        model.eval()
        metadata["weight_loading"] = loading
        write_json(metadata_file, metadata)
        generation = GenerationConfig(
            do_sample=False, max_new_tokens=GENERATION["max_tokens"], use_cache=True,
            eos_token_id=list(dict.fromkeys([tokenizer.eos_token_id, tokenizer.pad_token_id])),
            pad_token_id=tokenizer.pad_token_id,
        )

    repo_template = CHAT_TEMPLATE.read_text()
    export_template = (args.model_path / "chat_template.jinja").read_text()
    folder = Path(selection["dataset_dir"])
    with destination.open("x") as output, torch.inference_mode():
        for row in selection["samples"]:
            data = checked_images(row, folder)
            user, expert = (message["value"] for message in row["conversations"])
            ids, labels = encoder._encode_data_example([{"role": "user", "content": user}],
                                                        [{"role": "assistant", "content": expert}],
                                                        row["system"], "", data, [], [])
            gold = tokenizer.encode(expert + "<|im_end|>", add_special_tokens=False)
            start = len(ids) - len(gold)
            if labels != [-100] * start + gold or ids[start:] != gold:
                raise ValueError(f"SFT label mask mismatch for {sample_key(row)}")
            prompt = ids[:start]
            mm = template.mm_plugin._get_mm_inputs(data, [], [], processor)

            messages = request_messages(row, data)
            sent = [base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                    for part in messages[1]["content"] if part["type"] == "image_url"]
            with Image.open(BytesIO(sent[0])) as first, Image.open(BytesIO(sent[1])) as second:
                sent_mm = processor.image_processor([first.convert("RGB"), second.convert("RGB")], return_tensors="pt")
                sent_sizes = [list(first.size), list(second.size)]
            merge = processor.image_processor.merge_size ** 2
            visual_counts = [prod(grid) // merge for grid in sent_mm["image_grid_thw"].tolist()]
            rendered = {name: tokenizer.apply_chat_template(messages, chat_template=jinja, tokenize=False,
                                                             add_generation_prompt=True)
                        for name, jinja in (("repo", repo_template), ("export", export_template))}

            expanded = {name: expand_images(text, visual_counts) for name, text in rendered.items()}
            variants = {name: tokenizer.encode(text, add_special_tokens=False) for name, text in expanded.items()}
            index, branch = action_branch(tokenizer, expert)
            line = {key: row[key] for key in ("split", "scene_id", "trajectory_id", "step", "expected", "target")}
            decoded_prompt = tokenizer.decode(prompt, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            prompt_text = re.sub(r"(?:<\|image_pad\|>)+", "<|image_pad|>", decoded_prompt)
            line.update(expert_raw=expert, historical_vllm=row.get("historical_vllm"), training_prompt_ids=prompt,
                        train_prompt=prompt_text,
                        repo_prompt=rendered["repo"], exported_prompt=rendered["export"], sent_sizes=sent_sizes,
                        grids=mm["image_grid_thw"].tolist(), train_visual_tokens=image_tokens(tokenizer, prompt),
                        offline_visual_tokens=visual_counts,
                        offline_pixels_equal=torch.equal(mm["pixel_values"], sent_mm["pixel_values"]),
                        templates={name: compare_ids(value, prompt) for name, value in variants.items()},
                        regex_patch_equal=(patched.encode(expanded["repo"], add_special_tokens=False)
                                           == variants["repo"] and patched.encode(expert + "<|im_end|>",
                                                                                  add_special_tokens=False) == gold),
                        base_token_ids_equal=(base.encode(expanded["repo"], add_special_tokens=False)
                                              == variants["repo"] and base.encode(expert + "<|im_end|>",
                                                                                 add_special_tokens=False) == gold
                                              if base else None),
                        action_token_position=start + index, action_token_ids=branch)
            if not args.inputs_only:
                mm = {key: value.to(device, dtype=dtype) if value.is_floating_point() else value.to(device)
                      for key, value in mm.items()}
                batch = torch.tensor([ids], device=device)
                positions = torch.arange(start - 1, len(ids) - 1, device=device)
                logits = model(input_ids=batch, attention_mask=torch.ones_like(batch), **mm, use_cache=False,
                               logits_to_keep=positions).logits[0].float()
                log_probs = logits.log_softmax(dim=-1)
                loss = -log_probs[torch.arange(len(gold), device=device), batch[0, start:]]
                line.update(teacher_forcing_loss=loss.mean().item(), supervised_tokens=len(gold),
                            token_losses=loss.tolist(),
                            action_probability={name: log_probs[index, token].exp().item()
                                                for name, token in branch.items()})
                del logits, log_probs
                prompt_batch = batch[:, :start].contiguous()
                decoded = model.generate(input_ids=prompt_batch, attention_mask=torch.ones_like(prompt_batch),
                                         generation_config=generation, use_model_defaults=False, **mm)[0, start:].tolist()
                text = tokenizer.decode(decoded, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                line.update(transformers_raw=text, generated_ids=decoded, parsed=parse_reply(text))
            output.write(json.dumps(line, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            print(row["split"], *sample_key(row), line.get("transformers_raw", line["templates"]),
                  line.get("action_probability", ""), flush=True)


def parse_reply(text):
    try:
        return parse_action(text)
    except (ValueError, TypeError):
        return None


def vllm_run(args, selection, destination):
    from models.client import _redact, _session

    config, connection = inference_settings(args)
    folder = Path(selection["dataset_dir"])
    with _session(connection["api_key"]) as session, destination.open("x") as output:
        models = session.get(connection["base_url"] + "/models", timeout=args.timeout)
        models.raise_for_status()
        model_card = next((card for card in models.json()["data"] if card["id"] == connection["served_model"]), None)
        if model_card is None:
            raise ValueError(f"Service does not list {connection['served_model']!r}")
        write_json(args.directory / "vllm-model.json",
                   {"model": connection["served_model"], "root": model_card.get("root"),
                    "model_revision": args.model_revision, "requested_generation": config["generation"]})
        for row in selection["samples"]:
            payload = {"model": connection["served_model"], "messages": request_messages(row, checked_images(row, folder)),
                       **config["generation"]}
            if args.return_token_ids:
                payload["return_token_ids"] = True
            response = session.post(connection["base_url"] + "/chat/completions", json=payload, timeout=args.timeout)
            response.raise_for_status()
            raw = _redact(response.text, connection["api_key"])
            result = json.loads(raw)
            if result.get("model") != connection["served_model"]:
                raise ValueError(f"Unexpected response model {result.get('model')!r}")
            content = raw_reply({"raw_response": raw})
            line = {key: row[key] for key in ("split", "scene_id", "trajectory_id", "step", "expected")}
            choice = result["choices"][0]
            line.update(vllm_raw=content, parsed=parse_reply(content), usage=result.get("usage"), raw_response=raw,
                        prompt_token_ids=result.get("prompt_token_ids"), generated_ids=choice.get("token_ids"),
                        finish_reason=choice.get("finish_reason"), generation=config["generation"],
                        reported_model=result["model"], model_revision=args.model_revision)
            output.write(json.dumps(line, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            print(row["split"], *sample_key(row), content, flush=True)


def compare(args, selection):
    outputs = {}
    for backend in ("inputs", "transformers", "vllm"):
        path = args.directory / f"{backend}.jsonl"
        outputs[backend] = {sample_key(row): row for row in read_rows(path)} if path.exists() else {}
    rows = []
    for row in selection["samples"]:
        key = sample_key(row)
        tf = outputs["transformers"].get(key, {})
        audit = tf or outputs["inputs"].get(key, {})
        vllm = outputs["vllm"].get(key, {})
        entry = {k: row[k] for k in ("split", "scene_id", "trajectory_id", "step", "expected")}
        entry.update(transformers_raw=tf.get("transformers_raw"), teacher_forcing_loss=tf.get("teacher_forcing_loss"),
                     action_probability=tf.get("action_probability"), historical_vllm=row.get("historical_vllm"),
                     vllm_raw=vllm.get("vllm_raw"), training_prompt_tokens=len(audit.get("training_prompt_ids", [])),
                     vllm_usage=vllm.get("usage"), vllm_generation=vllm.get("generation"))
        if vllm.get("prompt_token_ids") is not None and audit:
            entry["vllm_vs_train_ids"] = compare_ids(vllm["prompt_token_ids"], audit["training_prompt_ids"])
        rows.append(entry)
    write_json(args.directory / "comparison.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    sub = {name: phases.add_parser(name) for name in ("prepare", "transformers", "vllm", "compare")}
    for command in sub.values():
        command.add_argument("--directory", type=Path, required=True)
    sub["prepare"].add_argument("--dataset-dir", type=Path, default=ACTION_DIR)
    sub["prepare"].add_argument("--historical", type=Path, nargs="*", default=[])
    tf = sub["transformers"]
    tf.add_argument("--model-path", type=Path, default=EXPERIMENT / "final_model")
    tf.add_argument("--base-model", type=Path)
    tf.add_argument("--training-config", type=Path)
    tf.add_argument("--device", default="cuda:0")
    tf.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    tf.add_argument("--threads", type=int, default=4)
    tf.add_argument("--inputs-only", action="store_true")
    tf.add_argument("--fingerprint", action="store_true", help="Calculate the SHA-256 of saved model shards.")
    add_model_args(sub["vllm"])
    sub["vllm"].add_argument("--return-token-ids", action="store_true")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args)
        return
    selection = json.loads((args.directory / "selection.json").read_text())
    if args.phase == "compare":
        compare(args, selection)
    elif args.phase == "vllm":
        vllm_run(args, selection, args.directory / "vllm.jsonl")
    else:
        transformers_run(args, selection, args.directory / ("inputs.jsonl" if args.inputs_only else "transformers.jsonl"))


if __name__ == "__main__":
    main()
