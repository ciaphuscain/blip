"""Evaluation of generated 3D structures (M5).

Reports measurable, honest metrics — not a claim of drug-likeness:
  * validity    — fraction whose perceived molecule sanitizes in RDKit.
  * geometry    — nearest-neighbour distance sanity and clash rate (atoms closer
                  than a physical minimum are unphysical).
  * containment — fraction of generated atoms within the pocket's spatial extent
                  (did the model place the ligand in the pocket?).
  * reconstruction RMSD — for the denoise-a-known-ligand sanity check.
"""

from __future__ import annotations

import numpy as np

from esp_dti.dti_gen.represent import decode_to_mol, decode_to_mol_valence

_CLASH = 0.9     # Å: closer than this between heavy atoms is unphysical
_BOND_HI = 2.0   # Å: typical heavy-atom covalent bond upper bound


def geometry_metrics(coords: np.ndarray) -> dict:
    coords = np.asarray(coords)
    n = len(coords)
    if n < 2:
        return {"n_atoms": int(n), "min_pair_dist": None, "clash_rate": 0.0,
                "frac_bonded_nn": 0.0}
    diff = coords[:, None, :] - coords[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    iu = np.triu_indices(n, k=1)
    pair = d[iu]
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)  # nearest-neighbour distance per atom
    return {
        "n_atoms": int(n),
        "min_pair_dist": float(pair.min()),
        "clash_rate": float((pair < _CLASH).mean()),
        "frac_bonded_nn": float(((nn >= _CLASH) & (nn <= _BOND_HI)).mean()),
    }


def validity(types: np.ndarray, coords: np.ndarray, *, decoder: str = "valence") -> dict:
    """Decode a point cloud and report whether it yields a sanitizable molecule.

    decoder: "valence" (M6 valence-aware connectivity decoder, default) or
    "perceive" (M5 RDKit geometry bond perception). The two are reported
    side-by-side by evaluate_samples so the M6 validity gain is measurable."""
    decode = decode_to_mol_valence if decoder == "valence" else decode_to_mol
    mol, flags = decode(types, coords)
    bad = ("failed", "no_valid", "no_fragment", "no_atoms")
    ok = mol is not None and not any(any(b in f for b in bad) for f in flags)
    smiles = None
    if ok:
        from rdkit import Chem
        try:
            smiles = Chem.MolToSmiles(mol) or None
        except Exception:  # noqa: BLE001
            ok, smiles = False, None
    return {"valid": bool(ok), "smiles": smiles, "flags": flags}


def pocket_containment(coords: np.ndarray, example) -> float:
    """Fraction of generated atoms within the pocket's radius of its centroid
    (both are in the pocket-centered frame, so the origin is the pocket center)."""
    pk = np.asarray(example.pocket_coords)
    if len(pk) == 0 or len(coords) == 0:
        return 0.0
    radius = float(np.linalg.norm(pk, axis=1).max())
    dist = np.linalg.norm(np.asarray(coords), axis=1)
    return float((dist <= radius).mean())


def evaluate_samples(samples, example=None) -> dict:
    """samples: list of (coords, type_idx). Aggregate validity + geometry (+ containment).

    Reports validity under both decoders so the M6 valence-aware decoder's gain
    over M5 geometry perception is visible in the same run."""
    geos, valids, valids_m5, contains = [], [], [], []
    smiles = []
    for coords, types in samples:
        geos.append(geometry_metrics(coords))
        v = validity(types, coords, decoder="valence")
        valids.append(v["valid"])
        valids_m5.append(validity(types, coords, decoder="perceive")["valid"])
        if v["smiles"]:
            smiles.append(v["smiles"])
        if example is not None:
            contains.append(pocket_containment(coords, example))

    def meanf(key):
        vals = [g[key] for g in geos if g[key] is not None]
        return float(np.mean(vals)) if vals else None

    out = {
        "n_samples": len(samples),
        "validity_rate": float(np.mean(valids)) if valids else 0.0,
        "validity_rate_perceive": float(np.mean(valids_m5)) if valids_m5 else 0.0,
        "mean_clash_rate": meanf("clash_rate"),
        "mean_frac_bonded_nn": meanf("frac_bonded_nn"),
        "mean_min_pair_dist": meanf("min_pair_dist"),
        "unique_valid_smiles": len(set(smiles)),
    }
    if contains:
        out["mean_pocket_containment"] = float(np.mean(contains))
    return out
