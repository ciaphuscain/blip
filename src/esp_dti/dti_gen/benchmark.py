"""C3 / BG10-BG11: head-to-head de-novo generation benchmark.

Scores the graph-first generator (`GraphGenerator`) against the coordinate-diffusion
baselines (`Generator(method="bonds"|"flow")`) on ONE scaffold-cold split, with an
identical de-novo metric family and the independent `dti_eval` panel. Each model is
decoded by its native path (graph-only for the graph model; geometry-connectivity for
diffusion, the M11/M12 convention), and connectivity is measured as "the decoded
molecule is a single fragment" so the comparison is apples-to-apples and does not
quietly reward one decode over another. The evaluator (`dti_eval`) shares no weights
or data with any generator.

Honest by construction: the graph model's connectivity is a guarantee, the diffusion
models' is not — the benchmark reports both plainly, with no fabricated figures.
"""

from __future__ import annotations

from statistics import median

import numpy as np
from rdkit import Chem, RDLogger

from esp_dti.dti_eval import chem as chemeval
from esp_dti.dti_eval import sa as saeval
from esp_dti.dti_gen.bonds import decode_with_bonds

RDLogger.DisableLog("rdApp.*")


def _canon(smiles):
    if not smiles:
        return None
    m = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(m, isomericSmiles=False) if m else None


def _decode(type_idx, coords, bm, *, connectivity):
    """Decode a sample WITHOUT largest-fragment extraction, so fragment count is
    observable. Returns (mol_or_None, n_fragments, valid_bool)."""
    if len(type_idx) == 0:
        return None, 0, False
    mol, flags = decode_with_bonds(type_idx, coords, bm, sanitize=True,
                                   valence_aware=False, largest_fragment=False,
                                   connectivity=connectivity)
    valid = mol is not None and not any(
        f.startswith("sanitize_failed") or f == "no_valid_atoms" for f in flags)
    if not valid:
        return mol, 0, False
    nfrag = len(Chem.GetMolFrags(mol, asMols=False, sanitizeFrags=False))
    return mol, nfrag, True


def _largest_fragment(mol):
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    return max(frags, key=lambda m: m.GetNumAtoms()) if len(frags) > 1 else mol


def score_samples(samples, train_canon):
    """samples: list of (type_idx, coords, bond_matrix, connectivity). Returns the
    unified metric dict used for every model."""
    n = n_conn = n_valid = 0
    qeds, sas, canons = [], [], []
    n_pains = 0
    for type_idx, coords, bm, connectivity in samples:
        n += 1
        mol, nfrag, valid = _decode(type_idx, coords, bm, connectivity=connectivity)
        if valid and nfrag == 1:
            n_conn += 1
        if not valid:
            continue
        n_valid += 1
        frag = _largest_fragment(mol)
        rep = chemeval.analyze(frag)
        if rep.qed is not None:
            qeds.append(rep.qed)
        if rep.pains_alerts:
            n_pains += 1
        sv = saeval.synthetic_accessibility(frag) if saeval.available() else None
        if sv is not None:
            sas.append(sv)
        smi = Chem.MolToSmiles(frag, isomericSmiles=False)
        canons.append(smi)
    uniq = {_canon(s) for s in canons} - {None}
    novel = uniq - train_canon
    return {
        "n_samples": n,
        "connected_rate": round(n_conn / max(n, 1), 4),
        "valid_rate": round(n_valid / max(n, 1), 4),
        "unique_rate_over_valid": round(len(uniq) / max(len(canons), 1), 4),
        "novel_rate_over_valid": round(len(novel) / max(len(canons), 1), 4),
        "qed_median": round(median(qeds), 3) if qeds else None,
        "sa_median": round(median(sas), 2) if sas else None,
        "pains_rate": round(n_pains / max(n_valid, 1), 4),
    }


def graph_samples(gg, test, *, samples, seed0=1000, constrained=False):
    """De-novo (type_idx, dummy coords, bond_matrix, 'matrix') from the graph model."""
    out = []
    s = seed0
    for ex in test:
        for _k in range(samples):
            s += 1
            if constrained:
                ti, bm = gg.sample_constrained(ex, seed=s, max_tries=8)
            else:
                ti, bm = gg.sample(ex, seed=s)
            out.append((ti, np.zeros((len(ti), 3)), bm, "matrix"))
    return out


def diffusion_samples(gen, test, *, samples, seed0=1000):
    """De-novo (type_idx, real coords, bond_matrix, 'geometry') from a bonds model."""
    out = []
    s = seed0
    for ex in test:
        for _k in range(samples):
            s += 1
            coords, type_idx, bm = gen.sample_bonds(ex, seed=s, use_size_prior=True)
            out.append((type_idx, coords, bm, "geometry"))
    return out


def train_canon_set(train):
    return {_canon(getattr(e, "smiles", None)) for e in train} - {None}
