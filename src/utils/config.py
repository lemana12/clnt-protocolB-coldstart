"""YAML config loader with simple `_base_` inheritance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if k == "_base_":
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_name = cfg.get("_base_")
    if base_name:
        base_path = path.parent / base_name
        if not base_path.suffix:
            base_path = base_path.with_suffix(".yaml")
        base_cfg = load_config(base_path)
        cfg = _deep_update(base_cfg, cfg)

    if overrides:
        cfg = _deep_update(cfg, overrides)
    return cfg
