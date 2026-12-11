"""Load and render checkpoints for the current RIPPLE model."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from modules.conditioning import ClassLabelConditioner
from modules.ripple import RIPPLE


def infer_sidecar_path(model_path: Path, suffix: str) -> Path:
    stem = model_path.name.removesuffix("_rift.safetensors")
    return model_path.with_name(f"{stem}_{suffix}")


def newest_checkpoint_path(model_dir: str | Path, dataset_name: str | None = None) -> Path:
    model_dir = Path(model_dir)
    pattern = f"{dataset_name}_E*_rift.safetensors" if dataset_name else "*_E*_rift.safetensors"
    candidates = sorted(model_dir.glob(pattern), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No checkpoints matching {pattern!r} found in {model_dir}")
    return candidates[-1]


def load_checkpoint_config(model_path: str | Path, config_path: str | Path | None = None) -> dict:
    model_path = Path(model_path)
    path = Path(config_path) if config_path else infer_sidecar_path(model_path, "config.json")
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_model_from_config(config: dict, device: torch.device):
    model_config = config["model"]
    architecture = model_config.get("architecture")
    if architecture not in {"ripple_velocity_adaln_v2", "ripple_velocity_adaln_v3"}:
        raise ValueError(f"Unsupported architecture {architecture!r}; use a checkpoint produced by the current dataset training entry point.")
    model = RIPPLE(
        local_features=architecture == "ripple_velocity_adaln_v3",
        coefficient_frequencies=model_config.get("coefficient_frequencies", 6),
        c_channels=model_config["image_channels"], d_channels=model_config["d_channels"],
        token_count=model_config["token_count"], rope_base=model_config.get("rope_base", 10000.),
        num_heads=model_config["num_heads"], block_count=model_config["block_count"],
        pos_freq=model_config.get("pos_freq", 6), coordinate_jitter=model_config.get("coordinate_jitter", 1.),
        processor_repeats=model_config["processor_repeats"],
        read_heads=model_config.get("read_heads"), write_heads=model_config.get("write_heads"),
        read_qk_channels=model_config.get("read_qk_channels"), read_v_channels=model_config.get("read_v_channels"),
        write_qk_channels=model_config.get("write_qk_channels"), write_v_channels=model_config.get("write_v_channels"),
        dropout=model_config.get("dropout", .1), attention_dropout=model_config.get("attention_dropout", 0.),
        checkpointing=model_config.get("checkpointing", True),
        query_chunk_size=model_config.get("query_chunk_size", 4096),
    ).to(device)
    conditioner = ClassLabelConditioner(model_config["num_classes"], model_config["token_count"],
                                        model_config["d_channels"]).to(device)
    return model, conditioner, model_config



def normalize_size(size):
    """Normalize a square side or (height,width) pair to positive integer pixels."""
    values = (size,size) if isinstance(size,int) else tuple(size)
    if len(values)!=2 or any(not isinstance(value,int) or value<1 for value in values):
        raise ValueError('Image sizes must be positive integer sides or (height,width) pairs')
    return values


def load_checkpoint(model_dir, dataset_name, device, model_path=None, conditioner_path=None, config_path=None):
    """Load the selected EMA model and vocabulary for inference or inspection."""
    path = Path(model_path) if model_path is not None else newest_checkpoint_path(model_dir,dataset_name)
    config = load_checkpoint_config(path,config_path)
    model,conditioner,_ = build_model_from_config(config,torch.device(device))
    vocabulary = Path(conditioner_path) if conditioner_path is not None else infer_sidecar_path(path,'conditioner.safetensors')
    model.load_state_dict(load_file(str(path)),strict=True)
    conditioner.load_state_dict(load_file(str(vocabulary)),strict=True)
    model.eval().requires_grad_(False)
    conditioner.eval().requires_grad_(False)
    return model,conditioner,config,path
