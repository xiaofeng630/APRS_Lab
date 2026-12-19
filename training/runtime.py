"""Project-local Qwen SFT template and configuration."""

import os
import sys
from copy import deepcopy

from configs.paths import ROOT, image_path

LORA_200_CONFIGS = ("train_action_200", "train_spatial_200")
HOS_FOV_LORA_EXPERIMENTS = {"hos_small_fov_lora": "EXP006", "hos_large_fov_lora": "EXP007"}
EXP001_CONFIG = "exp001_qwen3vl2b_hos_lora_r64"
APRS_SPATIAL_SFT_CONFIG = "aprs_spatial_sft_v1_lora"
EXP003_CONFIG = "exp003_qwen3vl4b_hos_lora"
EXP004_CONFIG = "exp004_qwen3vl4b_dog_lora"
EXP005_CONFIG = "exp005_qwen3vl4b_dog_overlay_lora"
APRS_SMALL_FOV_CONFIG = "aprs_small_fov_v1_lora"
APRS_SMALL_FOV_V2_CONFIG = "aprs_small_fov_v2_lora"
APRS_SMALL_FOV_V3_CONFIG = "aprs_small_fov_v3_lora"
APRS_SMALL_FOV_V4_CONFIG = "aprs_small_fov_v4_lora"
EXP015_CONFIG = "aprs_small_fov_exp015_lora"
APRS_SMALL_FOV_V5_CONFIG = "aprs_small_fov_v5_lora"
EXP017_CONFIG = "aprs_small_fov_exp017_lora"
UNMARKED_DATASET_VERSION = "v5_unmarked"
APRS_SMALL_FOV_EXPERIMENTS = {APRS_SMALL_FOV_CONFIG: "EXP008", APRS_SMALL_FOV_V2_CONFIG: "EXP011",
                              APRS_SMALL_FOV_V3_CONFIG: "EXP012", APRS_SMALL_FOV_V4_CONFIG: "EXP013",
                              EXP015_CONFIG: "EXP015", APRS_SMALL_FOV_V5_CONFIG: "EXP016", EXP017_CONFIG: "EXP017"}
APRS_SMALL_FOV_DATASET_VERSIONS = {"EXP008": "v1", "EXP011": "v2", "EXP012": "v3",
                                  "EXP013": "v4", "EXP015": "v4", "EXP016": "v5", "EXP017": UNMARKED_DATASET_VERSION}
HOS_LORA_EXPERIMENTS = {EXP001_CONFIG: "EXP001", EXP003_CONFIG: "EXP003"}
DOG_LORA_EXPERIMENTS = {EXP004_CONFIG: "EXP004", EXP005_CONFIG: "EXP005"}
LORA_EXPERIMENTS = {**HOS_LORA_EXPERIMENTS, **DOG_LORA_EXPERIMENTS, **HOS_FOV_LORA_EXPERIMENTS,
                    **APRS_SMALL_FOV_EXPERIMENTS}
EXP003_SMOKE_ALPHA = {16: 32, 32: 64, 64: 64}


def setup_local_runtime():
    # Set this before importing torch, Transformers or LLaMA-Factory.
    deps = str(ROOT / ".deps")
    if deps not in sys.path:
        sys.path.insert(0, deps)
    pythonpath = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    roots = [deps, str(ROOT)]
    os.environ["PYTHONPATH"] = os.pathsep.join([*roots, *(p for p in pythonpath if p and p not in roots)])
    defaults = {
        "HF_HOME": str(ROOT / ".cache/huggingface"),
        "MPLCONFIGDIR": str(ROOT / ".cache/matplotlib"),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "2",
    }
    for name, value in defaults.items():
        os.environ.setdefault(name, value)


def load_config(name):
    import yaml

    config = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    parent = {EXP003_CONFIG: EXP001_CONFIG, EXP004_CONFIG: EXP003_CONFIG, EXP005_CONFIG: EXP004_CONFIG,
              APRS_SPATIAL_SFT_CONFIG: EXP003_CONFIG,
              APRS_SMALL_FOV_V2_CONFIG: APRS_SMALL_FOV_CONFIG,
              APRS_SMALL_FOV_V3_CONFIG: APRS_SMALL_FOV_CONFIG,
              APRS_SMALL_FOV_V4_CONFIG: APRS_SMALL_FOV_V3_CONFIG,
              EXP015_CONFIG: APRS_SMALL_FOV_V4_CONFIG, APRS_SMALL_FOV_V5_CONFIG: APRS_SMALL_FOV_V4_CONFIG,
              EXP017_CONFIG: APRS_SMALL_FOV_V5_CONFIG}.get(name)
    if name in HOS_FOV_LORA_EXPERIMENTS or name == APRS_SMALL_FOV_CONFIG:
        parent = EXP003_CONFIG
    if parent:
        config = {**load_config(parent), **config}
    if name in HOS_FOV_LORA_EXPERIMENTS:
        model_path = os.getenv("APRS_HOS_FOV_MODEL_PATH", config["model_name_or_path"])
        data_root = os.getenv("APRS_HOS_FOV_DATASET_ROOT", os.path.dirname(config["dataset_dir"]))
        config["model_name_or_path"] = str(ROOT / model_path)
        config["dataset_dir"] = os.path.join(data_root, os.path.basename(config["dataset_dir"]))
    if name in APRS_SMALL_FOV_EXPERIMENTS:
        model_path = os.getenv("APRS_SMALL_FOV_MODEL_PATH") or config["model_name_or_path"]
        config["model_name_or_path"] = str(ROOT / model_path)
        config["dataset_dir"] = os.getenv("APRS_SMALL_FOV_DATASET_PATH") or config["dataset_dir"]
    for field in ("dataset_dir", "output_dir"):
        config[field] = str(ROOT / config[field])
    if name == EXP015_CONFIG:
        config["adapter_name_or_path"] = str(ROOT / config["adapter_name_or_path"])
    return config


def register_template():
    from llamafactory.data.converter import DATASET_CONVERTERS, SharegptDatasetConverter
    from llamafactory.data.formatter import StringFormatter
    from llamafactory.data.template import TEMPLATES

    class APRSSharegptConverter(SharegptDatasetConverter):
        def _find_medias(self, medias):
            if self.dataset_attr.load_from == "file":
                if isinstance(medias, str):
                    medias = str(image_path(medias))
                elif isinstance(medias, list):
                    medias = [str(image_path(item)) if isinstance(item, str) else item for item in medias]
            return super()._find_medias(medias)

    DATASET_CONVERTERS["sharegpt"] = APRSSharegptConverter
    template = deepcopy(TEMPLATES["qwen3_vl_nothink"])
    # Preserve the complete assistant response and its end-of-turn token.
    template.format_assistant = StringFormatter(slots=["{{content}}<|im_end|>"])
    TEMPLATES["aprs_qwen3_vl"] = template


def check_bf16_base(model):
    import torch

    if getattr(model, "is_quantized", False) or getattr(model, "quantization_method", None) is not None:
        raise RuntimeError("Expected an unquantized BF16 base model.")
    frozen_dtypes = {param.dtype for param in model.parameters()
                     if not param.requires_grad and param.is_floating_point()}
    if frozen_dtypes != {torch.bfloat16}:
        raise RuntimeError(f"Expected BF16 frozen weights, got {frozen_dtypes}.")


def inference_args(config, *, adapter=None):
    from llamafactory.hparams import get_infer_args

    keys = ("model_name_or_path", "template", "image_max_pixels", "image_min_pixels", "flash_attn",
            "stage", "finetuning_type", "quantization_method", "quantization_bit",
            "quantization_type", "double_quantization")
    options = {key: config[key] for key in keys if key in config}
    options.update(infer_dtype="bfloat16", do_sample=False, max_new_tokens=64)
    if adapter:
        options["adapter_name_or_path"] = str(adapter.resolve(strict=True))
    return get_infer_args(options)
