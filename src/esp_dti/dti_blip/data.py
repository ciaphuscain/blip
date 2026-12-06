"""Feature datasets for the ESP-DTI baseline (M2).

Builds the precomputed drug||target feature matrices and wraps them as torch
datasets returning (feature_vector, label). Column standardization is fit on
TRAIN ONLY and applied to val/test (the reference standardizes each split
independently; fitting on train is the correct choice and is documented).

Supports two input sources:
  * reference index-CSV folders (samples.csv/smiles.csv/sequence.csv), and
  * plain (smiles, sequence, label) lists (e.g. from an M1 standardized frame).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from esp_dti.dti_blip.featurize import drug_feature_matrix, simple_protein_matrix


class FeatureDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


@dataclass
class SplitArrays:
    smiles: list
    sequence: list
    label: np.ndarray


def load_reference_split(split_dir: str | Path) -> SplitArrays:
    """Load a reference index-CSV split folder into aligned lists."""
    d = Path(split_dir)
    samples = pd.read_csv(d / "samples.csv")
    smiles_df = pd.read_csv(d / "smiles.csv")
    seq_df = pd.read_csv(d / "sequence.csv")
    smi_col = "smiles" if "smiles" in smiles_df.columns else smiles_df.columns[-1]
    seq_col = "sequence" if "sequence" in seq_df.columns else seq_df.columns[-1]
    smiles = [smiles_df.iloc[int(i)][smi_col] for i in samples["smiles"].values]
    seqs = [seq_df.iloc[int(i)][seq_col] for i in samples["sequence"].values]
    labels = samples["interactions"].values.astype(np.int64)
    return SplitArrays(smiles=smiles, sequence=seqs, label=labels)


def arrays_from_standardized(df: pd.DataFrame, indices) -> SplitArrays:
    """Build a SplitArrays from an M1 standardized frame + positional indices."""
    sub = df.iloc[list(indices)]
    return SplitArrays(
        smiles=sub["drug_smiles"].tolist(),
        sequence=sub["sequence"].tolist(),
        label=sub["label"].values.astype(np.int64),
    )


def _protein_matrix(seqs, target_dim, backend, esm_model):
    if backend == "simple":
        return simple_protein_matrix(seqs, target_dim)
    if backend == "esm":
        from esp_dti.protein.esm_embed import esm_protein_matrix

        return esm_protein_matrix(seqs, target_dim=target_dim, model_name=esm_model)
    raise ValueError(f"unknown protein backend {backend!r} (use 'simple' or 'esm')")


def build_datasets(
    train: SplitArrays,
    val: SplitArrays | None,
    test: SplitArrays | None,
    *,
    feature_dim: int = 1024,
    protein_backend: str = "simple",
    esm_model: str = "esm2_t6_8M_UR50D",
):
    """Return (datasets dict, scaler stats). feature_dim split into drug/target halves."""
    half = feature_dim // 2

    def raw(split: SplitArrays) -> np.ndarray:
        drug = drug_feature_matrix(split.smiles, half)
        prot = _protein_matrix(split.sequence, half, protein_backend, esm_model)
        return np.concatenate([drug, prot], axis=1)

    X_train = raw(train)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std == 0, 1e-8, std)

    def standardize(X):
        return np.nan_to_num((X - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)

    out = {"train": FeatureDataset(standardize(X_train), train.label)}
    if val is not None:
        out["val"] = FeatureDataset(standardize(raw(val)), val.label)
    if test is not None:
        out["test"] = FeatureDataset(standardize(raw(test)), test.label)
    return out, {"mean": mean, "std": std, "feature_dim": feature_dim}
