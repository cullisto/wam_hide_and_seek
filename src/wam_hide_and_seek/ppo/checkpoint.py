"""Saving and restoring training state.

Spot VMs may be stopped with 30 seconds' notice, so files are replaced atomically: an
interrupted save leaves the previous checkpoint intact.
"""

import os
from pathlib import Path

import torch


def save_checkpoint(path: str | Path, state: dict) -> None:
    """Write ``state`` (tensors and plain Python values) to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict:
    """Read a checkpoint written by :func:`save_checkpoint`."""
    return torch.load(path, map_location=device, weights_only=True)
