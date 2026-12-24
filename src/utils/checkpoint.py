"""Resumable checkpoint I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def save_checkpoint(path: str | Path, state: dict[str, Any]) -> None:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, map_location: str | None = None) -> dict[str, Any]:
    import torch

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    # torch>=2.0 supports weights_only=; keep compatible with 1.13+cu116
    try:
        return torch.load(path, map_location=map_location or "cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location or "cpu")
