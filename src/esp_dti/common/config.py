"""Minimal, dependency-light config system.

A config is a plain dict assembled by deep-merging, in order:
  1. ``configs/default.yaml``
  2. an optional size profile from ``configs/sizes/<size>.yaml`` (smoke/tiny/...)
  3. optional in-code overrides

We deliberately avoid heavy config frameworks at M0. A stable content hash of
the resolved config is recorded in every run manifest so results are traceable
to the exact configuration that produced them.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

CONFIG_ROOT = Path(__file__).resolve().parents[3] / "configs"
VALID_SIZES = ("smoke", "tiny", "small", "base", "large")


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    """Recursively merge ``override`` into ``base`` (override wins)."""
    out = copy.deepcopy(dict(base))
    for key, val in override.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(val, Mapping):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config at {path} must be a mapping, got {type(data).__name__}.")
    return data


def load_config(
    size: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    config_root: Path | None = None,
) -> dict:
    """Assemble the resolved config dict.

    Parameters
    ----------
    size      One of VALID_SIZES, or None to use default.yaml as-is.
    overrides In-code overrides applied last.
    """
    root = Path(config_root) if config_root else CONFIG_ROOT
    cfg = _load_yaml(root / "default.yaml")

    if size is not None:
        if size not in VALID_SIZES:
            raise ValueError(f"Unknown size {size!r}; expected one of {VALID_SIZES}.")
        cfg = deep_merge(cfg, _load_yaml(root / "sizes" / f"{size}.yaml"))
        cfg["size"] = size

    if overrides:
        cfg = deep_merge(cfg, overrides)

    return cfg


def config_hash(cfg: Mapping[str, Any]) -> str:
    """Stable short hash of a config, for provenance in run manifests."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]
