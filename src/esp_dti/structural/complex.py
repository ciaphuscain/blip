"""End-to-end ingestion of one protein-ligand complex (M4).

parse -> prep (chains/altloc, partition waters/metals) -> choose ligand ->
pocket extraction -> quality assessment -> StructuralExample.

A StructuralExample is the reproducible unit the generation track trains on: a
pocket (residues + center + signature), a ligand (RDKit mol / SMILES / heavy
count + coords), the pocket protein sequence, and an honest quality report.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from esp_dti.structural.parse import AtomArray, ParsedStructure, ligand_from_pdb_block
from esp_dti.structural.pocket import _AA3TO1, DEFAULT_CUTOFF, Pocket, extract_pocket
from esp_dti.structural.prep import largest_ligand_by_resname, prep_structure
from esp_dti.structural.quality import QualityConfig, assess_quality


@dataclass
class StructuralExample:
    pdb_id: str
    pocket_signature: str
    pocket_center: list
    n_pocket_residues: int
    pocket_sequence: str            # one-letter, ordered by (chain,resseq)
    ligand_resname: str
    ligand_smiles: str | None
    ligand_heavy_atoms: int
    ligand_coords: list             # heavy-atom coords (N,3)
    ligand_elements: list
    resolution: float | None
    passed: bool
    quality: dict
    flags: list = field(default_factory=list)

    def to_record(self) -> dict:
        d = asdict(self)
        d.pop("ligand_coords", None)  # keep the manifest compact; coords live in arrays
        return d


def _pocket_sequence(protein: AtomArray, pocket: Pocket) -> str:
    """One-letter residues of the pocket, ordered by (chain, resseq, icode)."""
    seen = {}
    for i in range(len(protein)):
        if pocket.atom_mask[i] and protein.name[i] == "CA":
            key = (protein.chain[i], int(protein.resseq[i]), protein.icode[i])
            seen[key] = _AA3TO1.get(protein.resname[i], "X")
    return "".join(seen[k] for k in sorted(seen))


def _ligand_to_mol_smiles(het: AtomArray, mask, sdf_mol=None):
    """Return (mol, smiles, flags). Prefer an SDF mol; else perceive from PDB block."""
    from rdkit import Chem

    if sdf_mol is not None:
        try:
            return sdf_mol, Chem.MolToSmiles(sdf_mol), ["ligand_from_sdf"]
        except Exception:  # noqa: BLE001
            return sdf_mol, None, ["ligand_from_sdf", "smiles_failed"]
    # build a minimal PDB block for the chosen ligand atoms and perceive bonds
    lig = het.mask(mask)
    lines = []
    for i in range(len(lig)):
        x, y, z = lig.coords[i]
        lines.append(
            f"HETATM{i+1:5d} {lig.name[i]:<4}{lig.resname[i]:>3} A{int(lig.resseq[i]):4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {lig.element[i]:>2}"
        )
    block = "\n".join(lines) + "\nEND\n"
    mol, flags = ligand_from_pdb_block(block)
    smiles = None
    if mol is not None:
        try:
            smiles = Chem.MolToSmiles(mol) or None
        except Exception:  # noqa: BLE001
            flags = [*flags, "smiles_failed"]
    return mol, smiles, flags


def ingest_complex(parsed: ParsedStructure, *, chains=None, cutoff: float = DEFAULT_CUTOFF,
                   sdf_mol=None, ligand_resname: str | None = None,
                   cfg: QualityConfig | None = None) -> StructuralExample:
    prep = prep_structure(parsed.atoms, chains=chains, drop_hydrogens=False)
    flags = list(parsed.header_flags) + list(prep.flags)

    het = prep.ligand_candidates
    if ligand_resname is not None:
        sel_mask = het.resname == ligand_resname
        if not sel_mask.any():
            flags.append(f"requested_ligand_absent:{ligand_resname}")
            chosen = largest_ligand_by_resname(het)
        else:
            # restrict to a single copy of the requested resname
            sub = largest_ligand_by_resname(het.mask(sel_mask))
            chosen = None
            if sub is not None:
                full = np.zeros(len(het), dtype=bool)
                full[np.nonzero(sel_mask)[0][sub["mask"]]] = True
                chosen = {**sub, "mask": full}
    else:
        chosen = largest_ligand_by_resname(het)

    if chosen is None:
        return StructuralExample(
            pdb_id=parsed.pdb_id, pocket_signature="", pocket_center=[0, 0, 0],
            n_pocket_residues=0, pocket_sequence="", ligand_resname="",
            ligand_smiles=None, ligand_heavy_atoms=0, ligand_coords=[], ligand_elements=[],
            resolution=parsed.resolution, passed=False,
            quality={"passed": False, "reasons": ["no_ligand_found"], "flags": [], "metrics": {}},
            flags=[*flags, "no_ligand_found"],
        )

    lig = het.mask(chosen["mask"])
    heavy = lig.element != "H"
    lig_heavy_coords = lig.coords[heavy]
    lig_heavy_elems = lig.element[heavy].tolist()

    pocket = extract_pocket(prep.protein, lig_heavy_coords, cutoff=cutoff)
    flags += [f"pocket:{f}" for f in pocket.flags]

    protein_heavy = prep.protein.mask(~prep.protein.is_hydrogen)
    q = assess_quality(
        resolution=parsed.resolution, ligand_coords=lig.coords, ligand_elements=lig.element.tolist(),
        protein_heavy_coords=protein_heavy.coords, n_pocket_residues=pocket.n_residues, cfg=cfg,
    )

    _mol, smiles, lflags = _ligand_to_mol_smiles(het, chosen["mask"], sdf_mol=sdf_mol)
    flags += lflags
    if smiles is None:
        q.flags.append("ligand_smiles_unavailable")

    return StructuralExample(
        pdb_id=parsed.pdb_id,
        pocket_signature=pocket.signature,
        pocket_center=[round(float(c), 3) for c in pocket.center],
        n_pocket_residues=pocket.n_residues,
        pocket_sequence=_pocket_sequence(prep.protein, pocket),
        ligand_resname=str(chosen["resname"]),
        ligand_smiles=smiles,
        ligand_heavy_atoms=int(heavy.sum()),
        ligand_coords=lig_heavy_coords.round(3).tolist(),
        ligand_elements=lig_heavy_elems,
        resolution=parsed.resolution,
        passed=q.passed,
        quality={"passed": q.passed, "reasons": q.reasons, "flags": q.flags, "metrics": q.metrics},
        flags=flags,
    )
