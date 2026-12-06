"""Protein/ligand preparation (M4).

Policy (per the dataset plan): waters, metals and cofactors are NOT
blanket-stripped — they are partitioned out and flagged so downstream code can
choose to include them as pocket context. altLocs and chains are resolved
deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from esp_dti.structural.parse import AtomArray

# The 20 standard amino acids (+ common modified/ambiguous kept as protein).
STANDARD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "SEC", "PYL",  # selenomethionine etc. — treat as protein
}


@dataclass
class PreppedStructure:
    protein: AtomArray         # standard-residue ATOM atoms (altloc-resolved)
    ligand_candidates: AtomArray   # HETATM, non-water, non-metal, non-standard
    waters: AtomArray
    metals: AtomArray
    flags: list


def resolve_altlocs(atoms: AtomArray, policy: str = "highest_occupancy") -> tuple[AtomArray, int]:
    """Keep one atom per (chain,resseq,icode,name). On conflicts, highest occupancy
    (ties broken by altloc order). Returns (atoms, n_dropped)."""
    keys = {}
    keep = np.ones(len(atoms), dtype=bool)
    for i in range(len(atoms)):
        if atoms.altloc[i] == "":
            continue
        k = (atoms.chain[i], int(atoms.resseq[i]), atoms.icode[i], atoms.name[i])
        if k not in keys:
            keys[k] = i
        else:
            j = keys[k]
            # choose higher occupancy; tie -> lexicographically smaller altloc
            if (atoms.occupancy[i], -ord(atoms.altloc[j][:1] or "Z")) > (
                atoms.occupancy[j], -ord(atoms.altloc[i][:1] or "Z")):
                keep[j] = False
                keys[k] = i
            else:
                keep[i] = False
    return atoms.mask(keep), int((~keep).sum())


def select_chains(atoms: AtomArray, chains=None) -> AtomArray:
    if not chains:
        return atoms
    return atoms.mask(np.isin(atoms.chain, list(chains)))


def prep_structure(atoms: AtomArray, *, chains=None, drop_hydrogens: bool = False) -> PreppedStructure:
    flags = []
    atoms = select_chains(atoms, chains)
    atoms, n_alt = resolve_altlocs(atoms)
    if n_alt:
        flags.append(f"altloc_resolved:{n_alt}")
    if drop_hydrogens and atoms.is_hydrogen.any():
        flags.append(f"hydrogens_dropped:{int(atoms.is_hydrogen.sum())}")
        atoms = atoms.mask(~atoms.is_hydrogen)

    is_std_protein = (atoms.record == "ATOM") & np.isin(atoms.resname, list(STANDARD_AA))
    water = atoms.is_water
    metal = atoms.is_metal
    het = atoms.is_hetatm & ~water & ~metal & ~np.isin(atoms.resname, list(STANDARD_AA))

    protein = atoms.mask(is_std_protein)
    if len(protein) == 0:
        flags.append("no_standard_protein_atoms")
    if metal.any():
        flags.append(f"metals_present:{int(metal.sum())}")
    if water.any():
        flags.append(f"waters_present:{int(water.sum())}")
    return PreppedStructure(
        protein=protein,
        ligand_candidates=atoms.mask(het),
        waters=atoms.mask(water),
        metals=atoms.mask(metal),
        flags=flags,
    )


def largest_ligand_by_resname(het: AtomArray):
    """Pick the HETATM residue group with the most heavy atoms as THE ligand.

    Returns (resname, chain, resseq, mask) or None. Groups by (resname,chain,resseq)
    so a single ligand copy is selected, not all copies merged.
    """
    if len(het) == 0:
        return None
    heavy = het.element != "H"
    best = None
    groups = {}
    for i in range(len(het)):
        k = (het.resname[i], het.chain[i], int(het.resseq[i]))
        groups.setdefault(k, []).append(i)
    for k, idxs in groups.items():
        n_heavy = int(sum(heavy[i] for i in idxs))
        if best is None or n_heavy > best[1]:
            best = (k, n_heavy, idxs)
    if best is None:
        return None
    (resname, chain, resseq), _, idxs = best
    mask = np.zeros(len(het), dtype=bool)
    mask[idxs] = True
    return {"resname": resname, "chain": chain, "resseq": resseq, "mask": mask}
