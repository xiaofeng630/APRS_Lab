"""Self-captured dataset manifest and EXP004 smoke-test measurements."""

import json
import os
import sys
from hashlib import sha256 as new_hash
from pathlib import Path
from threading import Event, Lock, Thread

from data_builder.prepare import read_jsonl

SPLIT_SIZES = {"train": 355, "val": 23, "test": 24}


def dataset_manifest(directory, *, overlay=False):
    from .exp001 import sha256

    registry = directory / "dataset_info.json"
    statistics = directory / "statistics.json"
    registrations = json.loads(registry.read_text())
    stats = json.loads(statistics.read_text())
    if stats["camera"].get("egosphere_render", "raw") != ("overlay" if overlay else "raw"):
        raise ValueError(f"Unexpected Dog SFT EgoSphere rendering mode: {directory}")
    manifest = {"dataset_dir": str(directory), "split_seed": stats["seed"], "dataset_info_sha256": sha256(registry),
                "statistics_sha256": sha256(statistics), "splits": {}}
    owners = {}
    for split, expected in SPLIT_SIZES.items():
        path = directory / f"dog_{split}.jsonl"
        registration = registrations[f"dog_{split}"]
        rows = read_jsonl(path)
        entry = stats["splits"][split]
        if (registration != {"file_name": path.name, "formatting": "sharegpt",
                             "columns": {"messages": "conversations", "system": "system", "images": "images"}}
                or len(rows) != expected or entry["steps"] != expected):
            raise ValueError(f"Unexpected Dog SFT dataset registration or size: {path}")
        image_hash = new_hash()
        for row in rows:
            if owners.setdefault(row["scene_id"], split) != split:
                raise ValueError(f"Dog SFT panorama crosses splits: {row['scene_id']}")
            for image in row["images"]:
                relative = Path(image)
                media = directory / relative
                if (relative.is_absolute() or ".." in relative.parts
                        or not media.resolve(strict=True).is_relative_to(directory) or media.is_symlink()):
                    raise ValueError(f"Expected local Dog SFT media: {image}")
                image_hash.update(f"{relative.as_posix()} {sha256(media)}\n".encode())
        manifest["splits"][split] = {"path": str(path), "sha256": sha256(path), "samples": expected,
                                     "scene_ids": sorted({row["scene_id"] for row in rows}),
                                     "trajectories": entry["trajectories"], "move": entry["move"], "stop": entry["stop"],
                                     "images_sha256": image_hash.hexdigest()}
    return manifest


def select_smoke_data(config, directory, output, *, overlay=False):
    from .audit import audit_config
    from .exp001 import write_json

    report, candidates = audit_config(config, dog=True, overlay=overlay)
    source = Path(config["dataset_dir"])
    registry = json.loads((source / "dataset_info.json").read_text())
    selection = {}
    for split, entries in candidates.items():
        name = f"dog_{split}"
        entries.sort(key=lambda entry: (sum(entry[1]["visual_tokens"]), entry[1]["input_tokens"]), reverse=True)
        chosen = entries[:config["max_samples"]]
        missing = {"move", "stop"} - {measurement["action"] for _, measurement in chosen}
        if missing:
            chosen[-1] = next(item for item in entries if item[1]["action"] in missing)
        (directory / registry[name]["file_name"]).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row, _ in chosen))
        selection[split] = [{"trajectory_id": row["trajectory_id"], "step": row["step"], **measurement}
                            for row, measurement in chosen]
    del registry["dog_test"]
    write_json(directory / "dataset_info.json", registry)
    write_json(output / "smoke_selection.json", selection)
    write_json(output / "token_audit.json", report)
    return {**config, "dataset_dir": str(directory), "media_dir": str(source)}


class GpuMemory:
    """Sample NVML in parallel with the trainer to track actual device use."""

    def __enter__(self):
        import pynvml as nvml
        import torch

        nvml.nvmlInit()
        self.nvml = nvml
        try:
            gpu = torch.cuda.get_device_properties(0)
            self.handle = nvml.nvmlDeviceGetHandleByUUID(str(gpu.uuid))
            other = [p.pid for p in nvml.nvmlDeviceGetComputeRunningProcesses(self.handle) if p.pid != os.getpid()]
            if other:
                raise RuntimeError(f"GPU is already in use by compute processes {other}")
            self.environment = {"python": sys.version.split()[0], "cuda_runtime": torch.version.cuda,
                                "driver_version": nvml.nvmlSystemGetDriverVersion(),
                                "gpu": gpu.name, "compute_capability": [gpu.major, gpu.minor],
                                "gpu_total_bytes": nvml.nvmlDeviceGetMemoryInfo(self.handle).total,
                                "native_bf16": torch.cuda.is_bf16_supported(including_emulation=False)}
            self.phase = "setup"
            self.peaks = {}
            self.lock = Lock()
            self.stop = Event()
            self.sample()
            self.environment["gpu_used_before_model_bytes"] = self.peaks["setup"]["device_used_bytes"]
            self.thread = Thread(target=self.poll, daemon=True)
            self.thread.start()
        except BaseException:
            nvml.nvmlShutdown()
            raise
        return self

    def sample(self, phase=None):
        with self.lock:
            if phase:
                self.phase = phase
            peak = self.peaks.setdefault(self.phase, {"device_used_bytes": 0, "process_used_bytes": 0})
            memory = self.nvml.nvmlDeviceGetMemoryInfo(self.handle)
            peak["device_used_bytes"] = max(peak["device_used_bytes"], memory.used)
            for process in self.nvml.nvmlDeviceGetComputeRunningProcesses(self.handle):
                if process.pid == os.getpid() and 0 < process.usedGpuMemory <= memory.total:
                    peak["process_used_bytes"] = max(peak["process_used_bytes"], process.usedGpuMemory)

    def poll(self):
        while not self.stop.wait(.1):
            self.sample()

    def snapshot(self):
        with self.lock:
            return {phase: dict(values) for phase, values in self.peaks.items()}

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.nvml.nvmlShutdown()
