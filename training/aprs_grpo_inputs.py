"""Reconstruct the archived EXP009 inputs with the rollout runtime's processor."""

import argparse
import base64
import gzip
import hashlib
import json
from io import BytesIO
from math import isfinite, prod
from pathlib import Path
from time import monotonic

from configs.paths import ROOT

ROLLOUT = ROOT / "outputs/rollouts/EXP009_debug10_first"
SCORES = ROOT / "outputs/rewards/EXP009_debug10_first/scores.json"
MODEL = ROOT / "outputs/training/EXP008_qwen3vl4b_aprs_small_fov_v1_lora_r64"
OUTPUT = ROOT / "outputs/training/EXP009_debug_grpo_step1"
TEMPERATURE = 0.8
GENERATION = {"temperature": TEMPERATURE, "top_p": 1.0, "max_tokens": 64}
REQUEST_FIELDS = set(GENERATION) | {"model", "messages", "seed", "n", "stream",
                                     "return_token_ids", "return_tokens_as_token_ids", "logprobs", "top_logprobs"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_weights(policy, base, adapter):
    for folder, field in ((base, "base_sha256"), (adapter, "adapter_sha256")):
        for name, digest in policy[field].items():
            if sha(folder / name) != digest:
                raise ValueError(f"Archived policy weight or config mismatch: {folder / name}")


def verify_sampling(request, policy, seed):
    # The EXP008 vLLM command used --generation-config vllm. vLLM 0.29 defaults
    # to top_k=0, min_p=0, repetition_penalty=1 and frequency/presence penalties=0.
    if (set(request) != REQUEST_FIELDS or any(request[key] != value for key, value in GENERATION.items())
            or request["model"] != policy["served_model"] or request["n"] != 1 or request["stream"] is not False
            or request["seed"] != seed or policy["backend"] != "vllm" or policy["version"] != "0.29.0"
            or policy["logprobs_mode"] != "raw_logprobs"):
        raise ValueError("Archived request differs from the audited EXP008 sampling configuration")


def load_processor(rollout, policy):
    from importlib.metadata import version

    from transformers import AutoProcessor

    for package in ("transformers", "tokenizers", "Pillow"):
        if version(package) != policy["client_versions"][package]:
            raise ValueError(f"Use the original rollout runtime for preprocessing: {package}")
    base = Path(policy["base_path"])
    template_path = rollout / "chat_template.jinja"
    if sha(template_path) != policy["template_sha256"]:
        raise ValueError("Archived chat template checksum mismatch")
    template = template_path.read_text()
    processor = AutoProcessor.from_pretrained(base, use_fast=True, local_files_only=True)
    config = json.loads((base / "config.json").read_text())
    if config["text_config"]["attention_dropout"] != 0:
        raise ValueError("Expected zero attention dropout in the EXP008 base")
    return processor, template, config["image_token_id"]


def valid_completion(reason, tokens, eos):
    return (reason == "stop" and tokens[-1] == eos
            or reason == "length" and len(tokens) == GENERATION["max_tokens"] and tokens[-1] != eos)


def prepare_group(rollout, rows, fingerprints, policy, output, processor, template, image_token_id):
    import numpy as np
    import torch
    from PIL import Image

    from evaluation.aprs_rl_rollout import token_trace
    from evaluation.diagnose_exp002 import expand_images
    from models.inference import build_messages

    started = monotonic()
    output.mkdir()
    prepared, shapes = [], set()
    input_digest = hashlib.sha256()
    tokenizer = processor.tokenizer
    for row in rows:
        group, identity = row["group_id"], row["trajectory_id"]
        folder = rollout / "groups" / group / identity
        relative = (folder / "trajectory.json").relative_to(rollout).as_posix()
        content = (rollout / relative).read_bytes()
        if hashlib.sha256(content).hexdigest() != fingerprints[relative]:
            raise ValueError(f"Rollout changed since rewards were computed: {relative}")
        doc = json.loads(content)
        input_digest.update(hashlib.sha256(content).digest())
        if (not isfinite(row["advantage"]) or doc["policy"] != policy or doc["generation"] != GENERATION
                or doc["task_id"] != row["task_id"] or doc["trajectory_id"] != identity
                or doc["group_id"] != group or len(doc["steps"]) != row["decisions"]):
            raise ValueError(f"Rollout/Reward identity or policy mismatch: {identity}")
        records = []
        for index, step in enumerate(doc["steps"]):
            request_bytes = gzip.decompress((folder / step["request_file"]).read_bytes())
            response_bytes = (folder / step["response_file"]).read_bytes()
            input_digest.update(hashlib.sha256(request_bytes).digest())
            input_digest.update(hashlib.sha256(response_bytes).digest())
            request = json.loads(request_bytes)
            verify_sampling(request, policy, step["request_seed"])
            choice, prompt, generated, raw_logprobs = token_trace(
                json.loads(response_bytes))
            if (prompt != step["prompt_token_ids"] or generated != step["generated_token_ids"]
                    or raw_logprobs != step["old_policy_token_logprobs"]
                    or choice["finish_reason"] != step["finish_reason"]
                    or not valid_completion(choice["finish_reason"], generated, tokenizer.eos_token_id)
                    or tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    != choice["message"]["content"]):
                raise ValueError(f"Archived prompt or generated token mismatch: {identity}/{index}")
            messages = request["messages"]
            obs = doc["observations"][step["observation_index"]]
            with Image.open(rollout / obs["rgb"]) as rgb, Image.open(rollout / obs["egosphere"]) as ego:
                instruction = messages[1]["content"][-1]["text"].removeprefix("\nReferring instruction: ")
                rebuilt = build_messages(np.asarray(rgb), np.asarray(ego), instruction,
                                         system_prompt=messages[0]["content"])
            if rebuilt != messages:
                raise ValueError(f"Two-image wire request differs from stored observations: {identity}/{index}")
            images = []
            for part in messages[1]["content"]:
                if part["type"] == "image_url":
                    raw = base64.b64decode(part["image_url"]["url"].split(",", 1)[1], validate=True)
                    with Image.open(BytesIO(raw)) as image:
                        images.append(image.convert("RGB"))
            if len(images) != 2:
                raise ValueError("Expected ordered RGB and EgoSphere inputs")
            pixels = processor.image_processor(images, return_tensors="pt")
            grid = pixels["image_grid_thw"]
            counts = [prod(shape) // processor.image_processor.merge_size**2 for shape in grid.tolist()]
            rendered = tokenizer.apply_chat_template(messages, chat_template=template, tokenize=False,
                                                     add_generation_prompt=True)
            encoded = tokenizer.encode(expand_images(rendered, counts), add_special_tokens=False)
            if prompt != encoded or sum(counts) != prompt.count(image_token_id):
                raise ValueError(f"Retokenized prompt/vision tokens differ: {identity}/{index}")
            shapes.add(tuple(tuple(item) for item in grid.tolist()))
            name = f"{identity}-{index:02d}.pt"
            torch.save({
                "input_ids": torch.tensor([prompt + generated[:-1]], dtype=torch.long),
                "pixel_values": pixels["pixel_values"].to(torch.bfloat16),
                "image_grid_thw": grid,
                "generated": torch.tensor(generated, dtype=torch.long),
                "prompt_length": len(prompt),
            }, output / name)
            records.append({"file": name, "tokens": len(generated), "diagnostic_vllm_raw_logprobs": raw_logprobs})
        prepared.append({"trajectory_id": identity, "advantage": row["advantage"], "steps": records})
    decisions = sum(len(track["steps"]) for track in prepared)
    tokens = sum(step["tokens"] for track in prepared for step in track["steps"])
    report = {"trajectories": prepared, "decisions": decisions, "generated_tokens": tokens,
              "vision_grids": sorted(shapes), "input_sha256": input_digest.hexdigest(),
              "preparation_seconds": monotonic() - started}
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def prepare(rollout, scores_file, model, output):
    scores = json.loads(scores_file.read_text())
    for relative, digest in scores["source_sha256"].items():
        if sha(rollout / relative) != digest:
            raise ValueError(f"Rollout changed since rewards were computed: {relative}")
    plan = json.loads((rollout / "run.json").read_text())
    rows = scores["trajectories"]
    if (plan["group_size"] != 8 or plan["max_steps"] != 20 or plan["generation"] != GENERATION
            or len(scores["groups"]) != 1 or len(rows) != 8
            or [item["group_slot"] for item in rows] != list(range(1, 9))):
        raise ValueError("Expected the single complete debug group at the archived sampling settings")
    policy = plan["policy"]
    verify_weights(policy, Path(policy["base_path"]), model / "final_adapter")
    report = prepare_group(rollout, rows, scores["source_sha256"], policy, output, *load_processor(rollout, policy))
    decisions, tokens = report["decisions"], report["generated_tokens"]
    if (decisions, tokens) != (70, 1155):
        raise ValueError(f"Expected 70 decisions and 1,155 generated tokens, got {decisions}, {tokens}")
    report.update(policy=policy, sampling=GENERATION, rollout_sha256=scores["source_sha256"],
                  scores_sha256=sha(scores_file))
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {decisions} two-image requests and {tokens} generated tokens", flush=True)


def serve_groups(rollout, scores_file):
    import sys

    fingerprints = json.loads(scores_file.read_text())["source_sha256"]
    policy = json.loads((rollout / "run.json").read_text())["policy"]
    processor = load_processor(rollout, policy)
    for line in sys.stdin:
        request = json.loads(line)
        prepare_group(rollout, request["rows"], fingerprints, policy, Path(request["output"]), *processor)
        print("ready", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", type=Path, default=ROLLOUT)
    parser.add_argument("--scores", type=Path, default=SCORES)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--group-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.group_worker:
        serve_groups(args.rollout.resolve(), args.scores.resolve())
    elif args.output is None:
        parser.error("--output is required")
    else:
        prepare(args.rollout.resolve(), args.scores.resolve(), args.model.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
