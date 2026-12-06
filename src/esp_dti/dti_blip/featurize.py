"""Feature construction for the ESP-DTI baseline reproduction (M2).

Faithful to the reference implementation (Wu et al., AAAI-26;
github.com/qianwindfeng/ESP-DTI, model.py DrugTargetDataset), with two
deliberate, documented fixes:

  * The reference keys its ESM cache and its "simple" protein features on Python's
    ``hash()``, which is randomized per process (no PYTHONHASHSEED set) -> not
    reproducible. We use a stable sha1-derived seed instead.
  * Column standardization is fit on TRAIN ONLY (done in data.py), not per-split
    as the reference does.

Drug features (drug_dim = feature_dim // 2 = 512 by default):
  Morgan(radius 2, nBits = min(1024, drug_dim//2) = 256) || MACCS(167)
  || 12 RDKit descriptors (per-molecule normalized, as the reference does)
  -> concatenated (435) and zero-padded to drug_dim.

Protein features (target_dim = feature_dim // 2 = 512):
  * backend="esm": ESM-2 residue embeddings, mean-pooled, then TRUNCATED to
    target_dim (reference truncates; it is NOT a learned projection). See
    esp_dti.protein.esm_embed. Requires weights (HuggingFace or fair-esm).
  * backend="simple": AA composition (20) + 4 physico-chemical ratios, the rest
    filled with low-variance seeded noise. Network-free; used for CPU smoke. This
    is the reference's own ESM fallback and carries weak signal — not a
    substitute for ESM in real runs.
"""

from __future__ import annotations

import functools
import hashlib

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def _stable_seed(text: str, mod: int = 2**32) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16) % mod


def _morgan_generator(nbits: int):
    """Non-deprecated Morgan fingerprint generator (RDKit 2023.09+), cached."""

    from rdkit.Chem import rdFingerprintGenerator

    @functools.cache
    def _gen(n):
        return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n)

    return _gen(nbits)


def _rdkit():
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, Lipinski, MACCSkeys

    return Chem, Descriptors, Lipinski, MACCSkeys, DataStructs


def drug_features(smiles: str, drug_dim: int = 512) -> np.ndarray:
    """Morgan||MACCS||descriptors -> padded to drug_dim. Zeros on invalid SMILES."""
    Chem, Descriptors, Lipinski, MACCSkeys, DataStructs = _rdkit()
    out = np.zeros(drug_dim, dtype=np.float64)
    if not isinstance(smiles, str) or not smiles:
        return out
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return out

    morgan_nbits = min(1024, drug_dim // 2)  # = 256 for drug_dim 512
    morgan_fp = _morgan_generator(morgan_nbits).GetFingerprint(mol)
    morgan = np.zeros((morgan_nbits,), dtype=np.float64)
    DataStructs.ConvertToNumpyArray(morgan_fp, morgan)

    maccs_fp = MACCSkeys.GenMACCSKeys(mol)
    maccs = np.zeros((167,), dtype=np.float64)
    DataStructs.ConvertToNumpyArray(maccs_fp, maccs)

    desc = np.array([
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.NumAromaticRings(mol),
        Descriptors.NumAliphaticHeterocycles(mol),
        Descriptors.NumSaturatedRings(mol),
        Descriptors.NumHeteroatoms(mol),
        mol.GetNumHeavyAtoms(),
        mol.GetNumAtoms(),
    ], dtype=np.float64)
    # Reference's per-molecule normalization (mixes unlike descriptors; kept for
    # fidelity and flagged as a questionable choice in the M2 report).
    desc = (desc - desc.mean()) / (desc.std() + 1e-8)

    feat = np.concatenate([morgan, maccs, desc])
    if len(feat) > drug_dim:
        feat = feat[:drug_dim]
    elif len(feat) < drug_dim:
        feat = np.concatenate([feat, np.zeros(drug_dim - len(feat))])
    return feat


def simple_protein_features(seq: str, target_dim: int = 512) -> np.ndarray:
    """Reference ESM-fallback features: AA composition + 4 ratios + seeded noise.

    Weak signal (dims >= 24 are low-variance noise). For CPU smoke only; use the
    ESM backend for real runs.
    """
    if not isinstance(seq, str):
        seq = str(seq) if seq is not None else ""
    length = len(seq) if seq else 1

    aa_comp = np.array([seq.count(aa) / (len(seq) + 1e-8) for aa in AMINO_ACIDS])
    hydrophobic = sum(seq.count(a) for a in "AILMFWV") / length
    polar = sum(seq.count(a) for a in "NQSTY") / length
    positive = sum(seq.count(a) for a in "RKH") / length
    negative = sum(seq.count(a) for a in "DE") / length

    rng = np.random.default_rng(_stable_seed(seq, 10000))
    expanded = rng.normal(0, 0.1, target_dim)
    base = np.concatenate([aa_comp, [hydrophobic, polar, positive, negative]])
    expanded[: len(base)] = base
    return expanded


def drug_feature_matrix(smiles_list, drug_dim: int = 512) -> np.ndarray:
    return np.vstack([drug_features(s, drug_dim) for s in smiles_list])


def simple_protein_matrix(seq_list, target_dim: int = 512) -> np.ndarray:
    return np.vstack([simple_protein_features(s, target_dim) for s in seq_list])
