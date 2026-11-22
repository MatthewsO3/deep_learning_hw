"""The config, and what every run sets up first: the seed, the device, the mixed precision."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "configs" / "reference.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(dev: torch.device, enabled: bool = True):
    """Which autocast dtype to use, or None for full precision.

    bfloat16 on a GPU that supports it (Ampere and later, e.g. the local 3070):
    best range, needs no gradient scaler. Otherwise float16 on any other CUDA
    GPU (e.g. a Kaggle T4, which has no bf16): same speed/memory win, but it
    needs a gradient scaler in train.py to stay numerically stable. None (full
    precision) on CPU or when amp is off.
    """
    if not (enabled and dev.type == "cuda"):
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast(dev: torch.device, enabled: bool = True):
    """Mixed precision where the GPU supports it (bf16 preferred, else fp16); full precision else."""
    dt = amp_dtype(dev, enabled)
    return torch.autocast(dev.type, dtype=dt or torch.bfloat16, enabled=dt is not None)
