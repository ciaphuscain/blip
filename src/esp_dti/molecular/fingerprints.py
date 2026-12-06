"""Molecular fingerprints + similarity (M1).

Used by the leakage auditor (near-duplicate detection) and the cross-domain
cluster split (ECFP4 clustering). Baseline drug featurization (Morgan ∥ MACCS ∥
descriptors) for the model itself lands in M2; this module provides the
fingerprint primitives both need.

Requires RDKit (lazy import).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable


def _rdkit():
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, MACCSkeys

    return Chem, DataStructs, AllChem, MACCSkeys


@lru_cache(maxsize=200_000)
def morgan_fp(smiles: str, radius: int = 2, n_bits: int = 2048):
    """ECFP-like Morgan bit vector from a (standardized) SMILES. None on failure.

    Cached: each distinct SMILES is fingerprinted once, so repeated leakage-audit
    passes across many splits reuse the same fingerprints (big speedup).
    """
    Chem, _ds, AllChem, _maccs = _rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)


def maccs_fp(smiles: str):
    Chem, _ds, _allchem, MACCSkeys = _rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MACCSkeys.GenMACCSKeys(mol)


def tanimoto(fp_a, fp_b) -> float:
    _chem, DataStructs, _allchem, _maccs = _rdkit()
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def morgan_matrix(smiles_list: Iterable[str], radius: int = 2, n_bits: int = 2048):
    """Return (fps, valid_indices). fps aligned to valid_indices only."""
    fps, idx = [], []
    for i, smi in enumerate(smiles_list):
        fp = morgan_fp(smi, radius=radius, n_bits=n_bits)
        if fp is not None:
            fps.append(fp)
            idx.append(i)
    return fps, idx


def tanimoto_components(smiles_list, *, threshold: float = 0.9, radius: int = 2, n_bits: int = 2048):
    """Connected-component clustering where an edge is Tanimoto >= threshold.

    Unlike Butina sphere-exclusion, this GUARANTEES that any two molecules with
    Tanimoto >= threshold land in the same cluster (single-linkage). Holding out
    whole clusters therefore makes cross-boundary near-duplicate leakage at that
    threshold provably zero — and it matches the leakage auditor's near-dup test,
    so the two agree by construction. O(n^2) Tanimoto via fast C++ BulkTanimoto.
    """
    _chem, DataStructs, _allchem, _maccs = _rdkit()
    smiles_list = list(smiles_list)
    n = len(smiles_list)
    fps = [morgan_fp(s, radius=radius, n_bits=n_bits) for s in smiles_list]
    valid = [i for i, f in enumerate(fps) if f is not None]
    valid_fps = [fps[i] for i in valid]

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    for a_pos, i in enumerate(valid):
        if a_pos + 1 >= len(valid):
            break
        tail = valid_fps[a_pos + 1:]
        sims = DataStructs.BulkTanimotoSimilarity(valid_fps[a_pos], tail)
        for off, s in enumerate(sims):
            if s >= threshold:
                union(i, valid[a_pos + 1 + off])

    relabel, out = {}, []
    for i in range(n):
        r = find(i)
        if r not in relabel:
            relabel[r] = len(relabel)
        out.append(relabel[r])
    return out


def max_tanimoto_to_set(query_fp, ref_fps) -> float:
    """Highest Tanimoto between a query fingerprint and a set of reference fps."""
    if query_fp is None or not ref_fps:
        return 0.0
    _chem, DataStructs, _allchem, _maccs = _rdkit()
    sims = DataStructs.BulkTanimotoSimilarity(query_fp, list(ref_fps))
    return float(max(sims)) if sims else 0.0
