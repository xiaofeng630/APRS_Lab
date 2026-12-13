"""Atomic checkpoint persistence shared by EXP009 online and fixed-rollout GRPO."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory


def rng_state():
    import numpy as np
    import torch

    kind, keys, position, gaussian, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (kind, keys.tolist(), position, gaussian, cached),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state()}


def restore_rng(state):
    import numpy as np
    import torch

    random.setstate(state["python"])
    kind, keys, position, gaussian, cached = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"])


def adam_step(optimizer):
    if not optimizer.state:
        return 0
    steps = {int(state["step"].item()) for state in optimizer.state.values()}
    if len(steps) != 1:
        raise RuntimeError("Inconsistent AdamW step counters")
    return steps.pop()


def write_checkpoint(destination, step, cursor, model, optimizer, current_digest):
    import torch

    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent, prefix=".checkpoint-") as temporary:
        stage = Path(temporary) / "checkpoint"
        model.save_pretrained(stage / "adapter", selected_adapters=["current"],
                              safe_serialization=True, save_embedding_layers=False)
        torch.save({"global_step": step, "cursor": cursor,
                    "optimizer": optimizer.state_dict(), "rng": rng_state(),
                    "current_sha256": current_digest}, stage / "trainer_state.pt")
        stage.rename(destination)


def read_checkpoint(checkpoint):
    import torch

    return torch.load(checkpoint / "trainer_state.pt", map_location="cpu", weights_only=True)


def restore_checkpoint(checkpoint, saved, model, groups, optimizer):
    import torch
    from peft.utils import load_peft_weights

    from training.aprs_grpo_step import parameter_digest, restore_adapter

    restore_adapter(model, groups["current"], "current", load_peft_weights(checkpoint / "adapter/current", device="cpu"))
    if saved["current_sha256"] is not None and parameter_digest(groups["current"]) != saved["current_sha256"]:
        raise RuntimeError("Checkpoint Current adapter checksum mismatch")
    optimizer.load_state_dict(saved["optimizer"])
    step = saved["global_step"]
    expected_count = len(groups["current"]) if step else 0
    if adam_step(optimizer) != step or len(optimizer.state) != expected_count:
        raise RuntimeError("Checkpoint AdamW counter or parameter coverage mismatch")
    if step:
        stored_first = saved["optimizer"]["param_groups"][0]["params"][0]
        first = optimizer.param_groups[0]["params"][0]
        if any(not torch.equal(optimizer.state[first][key].cpu(), saved["optimizer"]["state"][stored_first][key])
               for key in ("exp_avg", "exp_avg_sq")):
            raise RuntimeError("Checkpoint AdamW moments did not restore")
    restore_rng(saved["rng"])
    restored = rng_state()
    if (restored["python"] != saved["rng"]["python"] or restored["numpy"] != saved["rng"]["numpy"]
            or not torch.equal(restored["torch_cpu"], saved["rng"]["torch_cpu"])
            or not torch.equal(restored["torch_cuda"], saved["rng"]["torch_cuda"])):
        raise RuntimeError("Checkpoint RNG state did not restore")
