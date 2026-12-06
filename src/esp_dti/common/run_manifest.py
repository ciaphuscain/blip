"""Run manifests: capture exactly where/how a run executed (reproducibility).

At M0 this is a lightweight JSON record (no MLflow dependency yet). It captures
the fields the project spec (Part IX) requires to reconstruct a result:
experiment id, config + hash, seed, device, hardware, software versions, git
commit, and timestamps.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from esp_dti.common.config import config_hash
from esp_dti.common.device import describe_compute, resolve_device


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def _package_versions() -> dict:
    versions: dict = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "yaml", "torch", "rdkit", "sklearn", "Bio"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[pkg] = None
    return versions


@dataclass
class RunManifest:
    experiment_id: str
    research_question: str = ""
    hypothesis: str = ""
    seed: int = 42
    device_request: str = "auto"
    device_resolved: str = field(default="")
    config: dict = field(default_factory=dict)
    config_hash: str = ""
    compute: dict = field(default_factory=dict)
    versions: dict = field(default_factory=dict)
    git_commit: str | None = None
    created_at: str = ""
    extra: dict = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        experiment_id: str,
        config: Mapping[str, Any] | None = None,
        *,
        seed: int = 42,
        device_request: str = "auto",
        research_question: str = "",
        hypothesis: str = "",
        **extra: Any,
    ) -> "RunManifest":
        cfg = dict(config or {})
        return cls(
            experiment_id=experiment_id,
            research_question=research_question,
            hypothesis=hypothesis,
            seed=seed,
            device_request=device_request,
            device_resolved=resolve_device(device_request),
            config=cfg,
            config_hash=config_hash(cfg) if cfg else "",
            compute=describe_compute(),
            versions=_package_versions(),
            git_commit=_git_commit(),
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            extra=dict(extra),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return p

    def platform_summary(self) -> str:
        return f"{platform.platform()} | device={self.device_resolved} | cfg={self.config_hash}"
