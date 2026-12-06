"""Frozen, hashed manifest of structural examples + their split (M4).

Makes the structural training set reproducible: records each example's compact
record (no raw coords), the split indices, the split audit, and a content hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class StructuralManifest:
    dataset: str
    examples: list                      # list of StructuralExample.to_record()
    split: dict = field(default_factory=dict)
    split_audit: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)

    def content_hash(self) -> str:
        payload = json.dumps(
            {"dataset": self.dataset, "examples": self.examples,
             "split": self.split, "config": self.config},
            sort_keys=True, separators=(",", ":"),
        )
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def summary(self) -> dict:
        n = len(self.examples)
        passed = sum(1 for e in self.examples if e.get("passed"))
        return {
            "dataset": self.dataset,
            "n_examples": n,
            "n_passed": passed,
            "n_failed": n - passed,
            "n_train": len(self.split.get("train", [])),
            "n_val": len(self.split.get("val", [])),
            "n_test": len(self.split.get("test", [])),
            "split_passed": self.split_audit.get("passed"),
            "hash": self.content_hash(),
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "dataset": self.dataset,
            "hash": self.content_hash(),
            "summary": self.summary(),
            "config": self.config,
            "split": self.split,
            "split_audit": self.split_audit,
            "examples": self.examples,
        }, indent=2, default=str))
        return p
