"""Shared utility helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Make training runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """Select MPS when available, then CUDA, then CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def batch_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute classification accuracy for a single batch."""
    predictions = logits.argmax(dim=-1)
    return (predictions == labels).float().mean().item()


def write_json(path: str | Path, payload: dict) -> None:
    """Write a JSON payload to disk, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
