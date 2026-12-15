"""Create local deployment views without changing downloaded training artifacts."""

import json
from pathlib import Path

import yaml

from configs.paths import ROOT
from data_builder.aprs_small_fov_test import sha


def main():
    base = Path("/home/xiaofeng/models/Qwen3-VL-4B-Instruct")
    for exp, version in [("EXP008", "v1"), ("EXP011", "v2"), ("EXP012", "v3")]:
        source = next(
            (ROOT / "outputs/training").glob(
                f"{exp}_qwen3vl4b_aprs_small_fov_{version}_lora_r64"
            )
        )
        target = ROOT / "outputs/deployment/Test400_models" / exp
        if target.exists():
            record = json.loads((target / "registration.json").read_text())
            if record["adapter_sha256"] != sha(
                source / "final_adapter/adapter_model.safetensors"
            ):
                raise ValueError(f"Existing deployment differs: {target}")
            print(target)
            continue
        (target / "final_adapter").mkdir(parents=True)
        config = yaml.safe_load((source / "config.yaml").read_text())
        config.update(
            model_name_or_path=str(base),
            dataset_dir=f"/home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_Train_{version}",
        )
        (target / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        for p in (source / "final_adapter").iterdir():
            destination = target / "final_adapter" / p.name
            if p.name == "adapter_config.json":
                settings = json.loads(p.read_text())
                settings["base_model_name_or_path"] = str(base)
                destination.write_text(json.dumps(settings, indent=2) + "\n")
            else:
                destination.symlink_to(p.resolve())
        for name in ["dataset_manifest.json", "metadata.json"]:
            (target / name).symlink_to((source / name).resolve())
        record = {
            "experiment_id": exp,
            "source": str(source),
            "base": str(base),
            "adapter_sha256": sha(source / "final_adapter/adapter_model.safetensors"),
            "path_mapping_only": True,
            "weight_copy": False,
        }
        (target / "registration.json").write_text(json.dumps(record, indent=2) + "\n")
        print(target)


if __name__ == "__main__":
    main()
