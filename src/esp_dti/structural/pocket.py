"""Binding-pocket extraction (M4).

A pocket is the set of protein residues with at least one atom within a cutoff
(default 8 Å) of any ligand heavy atom. We return the residue set, the pocket
atom mask, the pocket center, and a residue-signature string used later for
leakage-controlled splitting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from esp_dti.structural.parse import AtomArray

DEFAULT_CUTOFF = 8.0

# three-letter -> one-letter for the pocket sequence signature
_AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}


@dataclass
class Pocket:
    residues: list              # [(chain, resseq, icode, resname), ...] sorted
    atom_mask: np.ndarray       # bool over the protein AtomArray
    center: np.ndarray          # (3,) float
    cutoff: float
    n_residues: int
    n_atoms: int
    signature: str              # ordered one-letter residues (for similarity)
    flags: list = field(default_factory=list)


def _residue_key(atoms: AtomArray, i: int):
    return (atoms.chain[i], int(atoms.resseq[i]), atoms.icode[i], atoms.resname[i])


def extract_pocket(protein: AtomArray, ligand_coords: np.ndarray, *,
                   cutoff: float = DEFAULT_CUTOFF, include_hydrogens: bool = False) -> Pocket:
    """Residues of `protein` within `cutoff` of any ligand heavy atom."""
    flags = []
    prot = protein if include_hydrogens else protein.mask(~protein.is_hydrogen)
    ligand_coords = np.asarray(ligand_coords, dtype=float).reshape(-1, 3)
    if len(prot) == 0 or len(ligand_coords) == 0:
        return Pocket([], np.zeros(len(protein), dtype=bool), np.zeros(3), cutoff, 0, 0, "",
                      ["empty_input"])

    # nearest ligand distance per protein atom
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(ligand_coords)
        dmin, _ = tree.query(prot.coords, k=1)
    except Exception:  # noqa: BLE001 - fall back to dense if scipy missing
        diff = prot.coords[:, None, :] - ligand_coords[None, :, :]
        dmin = np.sqrt((diff ** 2).sum(-1)).min(axis=1)
        flags.append("dense_distance_fallback")

    near = dmin <= cutoff
    # map "near" atoms (in the H-filtered array) back to residues, then mark all
    # atoms of those residues in the ORIGINAL protein array.
    near_res = {_residue_key(prot, i) for i in np.nonzero(near)[0]}
    orig_mask = np.array([_residue_key(protein, i) in near_res for i in range(len(protein))])

    residues = sorted(near_res, key=lambda r: (r[0], r[1], r[2]))
    center = prot.coords[near].mean(axis=0) if near.any() else np.zeros(3)
    signature = "".join(_AA3TO1.get(r[3], "X") for r in residues)
    if not residues:
        flags.append("no_pocket_residues")
    return Pocket(residues=residues, atom_mask=orig_mask, center=center, cutoff=cutoff,
                  n_residues=len(residues), n_atoms=int(orig_mask.sum()),
                  signature=signature, flags=flags)
