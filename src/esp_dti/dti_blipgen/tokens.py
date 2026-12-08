"""BG1: real token streams for multimodal fusion.

Three token sources, each a ``(n_tokens, feat)`` matrix of **invariant** features (no
raw coordinates leak into the fusion features, so conditioning on them cannot break
the coordinate network's E(3)-equivariance — BG0 risk #4):

* molecule-graph atom tokens — richer per-atom RDKit chemistry (element, degree,
  charge, hybridization, aromaticity, ring membership, H count, a chirality sign)
  plus a bond edge list; ``GenExample`` stores only element, so these are extracted
  fresh here (the audit's "new RDKit featurizer");
* pocket structure atom tokens — element + distance-to-centroid (invariant geometry);
* protein residue tokens — ESM-2 per-residue embeddings (``esm_residue_embedding``),
  the token stream the pooled prediction pipeline discarded.

Coordinates are carried separately (for the geometry network), never inside these
feature vectors.
"""

from __future__ import annotations

import numpy as np

# small element vocab for molecule atoms (index 0 = other)
ATOM_ELEMENTS = ["X", "C", "N", "O", "S", "F", "P", "Cl", "Br", "I", "B", "H"]
_ELEM_IDX = {s: i for i, s in enumerate(ATOM_ELEMENTS)}
_HYB = ["S", "SP", "SP2", "SP3", "SP3D", "SP3D2", "OTHER"]
_HYB_IDX = {s: i for i, s in enumerate(_HYB)}
ATOM_FEAT_DIM = len(ATOM_ELEMENTS) + 1 + 1 + len(_HYB) + 1 + 1 + 1 + 1
BOND_FEAT_DIM = 4 + 1 + 1  # order one-hot (none/single/double/triple-ish) + conj + ring


def _onehot(idx, n):
    v = np.zeros(n, dtype=np.float32)
    if 0 <= idx < n:
        v[idx] = 1.0
    return v


def atom_feature_matrix(mol) -> np.ndarray:
    """(N, ATOM_FEAT_DIM) invariant per-atom features from an RDKit mol."""
    from rdkit import Chem
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    rows = []
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        elem = _onehot(_ELEM_IDX.get(sym, 0), len(ATOM_ELEMENTS))
        hyb = _onehot(_HYB_IDX.get(str(a.GetHybridization()), len(_HYB) - 1), len(_HYB))
        # chirality as a signed scalar (R=+1, S=-1, none=0) — a parity-aware feature
        tag = a.GetChiralTag()
        chiral = {Chem.ChiralType.CHI_TETRAHEDRAL_CW: 1.0,
                  Chem.ChiralType.CHI_TETRAHEDRAL_CCW: -1.0}.get(tag, 0.0)
        rows.append(np.concatenate([
            elem,
            [float(a.GetDegree())],
            [float(a.GetFormalCharge())],
            hyb,
            [float(a.GetIsAromatic())],
            [float(a.IsInRing())],
            [float(a.GetTotalNumHs())],
            [chiral],
        ]).astype(np.float32))
    return np.stack(rows) if rows else np.zeros((0, ATOM_FEAT_DIM), dtype=np.float32)


def bond_index_and_attr(mol):
    """(edge_index (2,E) int, edge_attr (E, BOND_FEAT_DIM)) — directed both ways."""
    from rdkit import Chem
    order_map = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2,
                 Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 2}
    ei, ea = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        o = order_map.get(b.GetBondType(), 1)
        attr = np.concatenate([_onehot(o, 4),
                               [float(b.GetIsConjugated())],
                               [float(b.IsInRing())]]).astype(np.float32)
        for a, c in ((i, j), (j, i)):
            ei.append((a, c))
            ea.append(attr)
    if not ei:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, BOND_FEAT_DIM), np.float32)
    return np.asarray(ei, dtype=np.int64).T, np.stack(ea)


def pocket_token_features(example) -> np.ndarray:
    """(M, Fp) invariant pocket tokens: element one-hot + distance-to-centroid."""
    from esp_dti.dti_gen.represent import N_POCKET_TYPES
    pt = np.asarray(example.pocket_types)
    pc = np.asarray(example.pocket_coords, dtype=float)
    if len(pt) == 0:
        return np.zeros((0, N_POCKET_TYPES + 1), dtype=np.float32)
    centroid = pc.mean(axis=0)
    r = np.linalg.norm(pc - centroid, axis=1, keepdims=True)
    oh = np.zeros((len(pt), N_POCKET_TYPES), dtype=np.float32)
    oh[np.arange(len(pt)), np.clip(pt, 0, N_POCKET_TYPES - 1)] = 1.0
    return np.concatenate([oh, r.astype(np.float32)], axis=1)


def mol_graph_tokens(mol):
    """Convenience: (atom_features, edge_index, edge_attr) for an RDKit mol."""
    return atom_feature_matrix(mol), *bond_index_and_attr(mol)


def protein_residue_tokens(seq: str, *, model_name: str = "esm2_t6_8M_UR50D",
                           device: str = "cpu") -> np.ndarray:
    """(L, H) ESM-2 residue tokens. Thin wrapper; requires transformers + weights,
    so it is exercised in integration, not CPU unit tests."""
    from esp_dti.protein.esm_embed import esm_residue_embedding
    return esm_residue_embedding(seq, model_name=model_name, device=device)
