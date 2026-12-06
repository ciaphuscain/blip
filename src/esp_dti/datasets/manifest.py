"""Frozen, hashed split + dataset manifests (M1).

A manifest pins exactly which rows/entities fall in train/val/test so a result
is reproducible from identifiers alone (spec Part IV.8.5 / Part IX). Splits are
stored as positional indices plus a content hash; the dataset itself is pinned
by a hash of its standardized key columns so a manifest can detect if the
underlying data changed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Stable hash of the standardized dataset's identity columns + labels."""
    cols = [c for c in ("drug_id", "protein_id", "inchikey", "seq_hash", "label") if c in df.columns]
    blob = df[cols].astype(str).to_csv(index=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _split_hash(split: dict) -> str:
    payload = json.dumps(
        {k: split[k] for k in ("train", "val", "test")}, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass
class SplitManifest:
    dataset: str
    split_type: str
    dataset_fingerprint: str
    split_hash: str
    n_train: int
    n_val: int
    n_test: int
    meta: dict = field(default_factory=dict)
    train: list = field(default_factory=list)
    val: list = field(default_factory=list)
    test: list = field(default_factory=list)

    @classmethod
    def create(cls, dataset: str, df: pd.DataFrame, split: dict) -> "SplitManifest":
        return cls(
            dataset=dataset,
            split_type=str(split.get("meta", {}).get("type", "unknown")),
            dataset_fingerprint=dataframe_fingerprint(df),
            split_hash=_split_hash(split),
            n_train=len(split["train"]), n_val=len(split["val"]), n_test=len(split["test"]),
            meta=split.get("meta", {}),
            train=split["train"], val=split["val"], test=split["test"],
        )

    def save(self, splits_dir: str | Path) -> Path:
        d = Path(splits_dir)
        d.mkdir(parents=True, exist_ok=True)
        safe = self.split_type.replace(":", "_").replace("/", "_")
        p = d / f"{self.dataset}__{safe}__{self.split_hash}.json"
        p.write_text(json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8")
        return p

    def verify_against(self, df: pd.DataFrame) -> bool:
        """True iff the dataframe still matches the fingerprint this split was built on."""
        return dataframe_fingerprint(df) == self.dataset_fingerprint


def load_split_manifest(path: str | Path) -> SplitManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return SplitManifest(**data)
