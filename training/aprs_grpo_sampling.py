"""Batched native Transformers rollout for the existing APRS search environment."""

import gzip
import hashlib
import json
from time import monotonic

import numpy as np
import torch
from transformers import GenerationConfig

from evaluation.aprs_rl_rollout import TEMPLATE
from evaluation.aprs_test import CAMERA, MAX_STEPS, score_track, strict_move
from evaluation.hos_rollout import track_loop
from models.client import _image_part
from models.inference import Inference, build_messages, parse_action, training_image
from tools.aprs_annotator.session import atomic_write, write_json
from tools.aprs_annotator.small_fov_session import SYSTEM
from training.aprs_grpo_inputs import GENERATION

GROUP_SIZE = 8


def decision_inputs(processor, template, rgb, ego, instruction, *, full=False):
    images = []

    def image_part(pixels):
        image = training_image(pixels)
        images.append(image)
        return _image_part(np.asarray(image)) if full else {"type": "image"}

    messages = build_messages(rgb, ego, instruction, system_prompt=SYSTEM, image_part=image_part)
    text = processor.tokenizer.apply_chat_template(messages, chat_template=template, tokenize=False,
                                                    add_generation_prompt=True)
    encoding = processor(text=[text], images=images, add_special_tokens=False, return_tensors="pt")
    grid = encoding["image_grid_thw"]
    prompt = encoding["input_ids"]
    merge = processor.image_processor.merge_size
    if (grid.shape != (2, 3) or not encoding["attention_mask"].all()
            or (prompt == processor.image_token_id).sum() != (grid.prod(dim=1) // merge**2).sum()
            or prompt.size(1) + GENERATION["max_tokens"] > 2048):
        raise ValueError("Native APRS input requires two valid image grids and an unpadded prompt within 2048 tokens")
    return {"input_ids": prompt, "attention_mask": encoding["attention_mask"],
            "image_grid_thw": grid, "pixel_values": encoding["pixel_values"].bfloat16()}, messages


def generation_config(tokenizer):
    return GenerationConfig(
        do_sample=True, num_beams=1, num_return_sequences=1, max_new_tokens=GENERATION["max_tokens"],
        temperature=GENERATION["temperature"], top_p=GENERATION["top_p"], top_k=0,
        repetition_penalty=1.0, min_p=None, use_cache=True, cache_implementation="dynamic",
        eos_token_id=list(dict.fromkeys([tokenizer.eos_token_id, tokenizer.pad_token_id])),
        pad_token_id=tokenizer.pad_token_id, output_scores=True, return_dict_in_generate=True,
        renormalize_logits=False,
    )


def sampled_tokens(sequence, scores, row, prompt_length, eos_ids):
    tokens = sequence[prompt_length:].tolist()
    if not tokens or len(tokens) != len(scores):
        raise RuntimeError("Generation returned inconsistent IDs and sampling scores")
    values = []
    reason = "length"
    for index, (token, step_scores) in enumerate(zip(tokens, scores, strict=True)):
        probabilities = step_scores[row].float().log_softmax(dim=-1)
        values.append(probabilities[token])
        if token in eos_ids:
            reason = "stop"
            break
    logprobs = torch.stack(values).cpu()
    if not torch.isfinite(logprobs).all():
        raise RuntimeError("Nonfinite native sampling logprobs")
    return tokens[:index + 1], logprobs, reason


def sample_batch(model, features, config):
    if len({item["input_ids"].size(1) for item in features}) != 1:
        raise ValueError("Batched decisions must be unpadded prompts of the same task/grid shape")
    batch = {key: torch.cat([item[key] for item in features]).to("cuda") for key in features[0]}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        result = model.generate(**batch, generation_config=config, use_model_defaults=False)
        sequences = result.sequences.cpu()
        return [
            sampled_tokens(sequence, result.scores, row, batch["input_ids"].shape[1], config.eos_token_id)
            for row, sequence in enumerate(sequences)
        ]


def action_reply(text, reason, yaw, pitch, elapsed):
    def request(_rgb, _ego, _instruction, *, pan, tilt):
        try:
            if reason != "stop":
                raise ValueError(f"模型没有正常完成，finish_reason={reason!r}")
            action, error = parse_action(text, pan=pan, tilt=tilt), None
        except ValueError as problem:
            action, error = None, str(problem)
        return Inference("old", elapsed, text, action, error, "local", None,
                         {"content": text, "finish_reason": reason, "response_received": True})

    return strict_move(request, None, None, None, pan=yaw, tilt=pitch)


def sample_group(model, processor, output, directory, name, task, row, panorama, batch_size, archive):
    template = TEMPLATE.read_text()
    config = generation_config(processor.tokenizer)
    full = archive in ("debug", "full")
    folders = {slot: directory / f"trajectory-{slot:02d}" for slot in range(1, GROUP_SIZE + 1)}
    documents, active, pending = {}, {}, {}
    for slot, folder in folders.items():
        active[slot] = track_loop(output, name, task, panorama, MAX_STEPS, camera=CAMERA,
                                  numbered=True, folder=folder if full else None)
        pending[slot] = next(active[slot])
    decisions = {slot: [] for slot in folders}
    generate_seconds = 0.0
    calls = 0
    while pending:
        slots = list(pending)
        for start in range(0, len(slots), batch_size):
            batch = slots[start:start + batch_size]
            requests = [decision_inputs(processor, template, *pending[slot][:3], full=full) for slot in batch]
            started = monotonic()
            responses = sample_batch(model, [feature for feature, _ in requests], config)
            elapsed = monotonic() - started
            generate_seconds += elapsed
            calls += 1
            for slot, (features, messages), (tokens, old_logprobs, reason) in zip(
                    batch, requests, responses, strict=True):
                text = processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                prompt = features["input_ids"]
                index = len(decisions[slot])
                ids = torch.tensor(tokens, dtype=torch.long)
                teacher = {"input_ids": torch.cat((prompt, ids[None, :-1]), dim=1),
                           "pixel_values": features["pixel_values"], "image_grid_thw": features["image_grid_thw"],
                           "generated": ids, "prompt_length": prompt.size(1)}
                record = {"generated_token_ids": tokens, "behavior_logprobs": old_logprobs.tolist(),
                          "prompt_token_count": prompt.size(1),
                          "prompt_ids_sha256": hashlib.sha256(prompt.numpy().tobytes()).hexdigest()}
                if full:
                    record["prompt_token_ids"] = prompt[0].tolist()
                    record["request_file"] = f"{index:02d}_request.json.gz"
                    body = json.dumps({"messages": messages, **GENERATION}, ensure_ascii=False).encode()
                    atomic_write(folders[slot] / record["request_file"], gzip.compress(body, mtime=0))
                decisions[slot].append((teacher, old_logprobs, record))
                yaw, pitch = pending.pop(slot)[3:]
                try:
                    pending[slot] = active[slot].send(action_reply(text, reason, yaw, pitch, elapsed / len(batch)))
                except StopIteration as finished:
                    doc = finished.value
                    doc.update(group_id=directory.name, group_slot=slot, trajectory_id=folders[slot].name,
                               metrics=score_track(doc, row, True))
                    for step, (_, _, metadata) in zip(doc["steps"], decisions[slot], strict=True):
                        step.update(metadata)
                    documents[slot] = doc
                    if full:
                        write_json(folders[slot] / "trajectory.json", doc)
        if sum(map(len, decisions.values())) % (GROUP_SIZE * 2) == 0 or not pending:
            print(f"[EXP009 rollout] {len(documents)}/{GROUP_SIZE} trajectories, "
                  f"{sum(map(len, decisions.values()))} decisions", flush=True)
    return [documents[slot] for slot in folders], [decisions[slot] for slot in folders], generate_seconds, calls
