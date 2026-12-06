"""3D molecular + pocket representation for the generation baseline (M5).

A GenExample holds a ligand (heavy-atom types + coords) and its pocket (protein
heavy-atom types + coords), both expressed in a pocket-local frame (centered on
the pocket centroid) so the generative model never has to learn absolute
position — translation is handled by centering, rotation by the equivariant
network.

Tensorization pads a batch of variable-size ligands to a common length with a
mask. Decoding turns generated (types, coords) back into an RDKit molecule (bonds
perceived from geometry) so chemical validity can be measured.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Heavy-atom element vocabulary for ligands (index 0 reserved for UNK/pad type).
LIGAND_ELEMENTS = ["UNK", "C", "N", "O", "S", "F", "P", "CL", "BR", "I", "B"]
LIG_ELEM_TO_IDX = {e: i for i, e in enumerate(LIGAND_ELEMENTS)}
N_LIGAND_TYPES = len(LIGAND_ELEMENTS)

# Protein pocket element vocabulary (coarser; proteins are mostly C/N/O/S).
POCKET_ELEMENTS = ["UNK", "C", "N", "O", "S"]
POCKET_ELEM_TO_IDX = {e: i for i, e in enumerate(POCKET_ELEMENTS)}
N_POCKET_TYPES = len(POCKET_ELEMENTS)


@dataclass
class GenExample:
    pdb_id: str
    ligand_types: np.ndarray      # (N,) int into LIGAND_ELEMENTS
    ligand_coords: np.ndarray     # (N,3) float, pocket-centered
    pocket_types: np.ndarray      # (M,) int into POCKET_ELEMENTS
    pocket_coords: np.ndarray     # (M,3) float, pocket-centered
    center: np.ndarray            # (3,) original pocket centroid
    smiles: str | None = None

    @property
    def n_ligand(self):
        return len(self.ligand_types)

    @property
    def n_pocket(self):
        return len(self.pocket_types)


def _elem_indices(elements, mapping):
    return np.array([mapping.get(str(e).upper(), 0) for e in elements], dtype=np.int64)


def build_gen_example(parsed, *, ligand_resname=None, sdf_mol=None, cutoff: float = 8.0,
                      pocket_max_atoms: int | None = 600) -> GenExample | None:
    """Reuse the M4 stack to produce a GenExample with full pocket atom coords.

    Returns None if no ligand or no pocket atoms are found.
    """
    from esp_dti.structural.pocket import extract_pocket
    from esp_dti.structural.prep import largest_ligand_by_resname, prep_structure

    prep = prep_structure(parsed.atoms, drop_hydrogens=True)
    het = prep.ligand_candidates
    if ligand_resname is not None and (het.resname == ligand_resname).any():
        sub = largest_ligand_by_resname(het.mask(het.resname == ligand_resname))
        mask = np.zeros(len(het), dtype=bool)
        if sub is not None:
            mask[np.nonzero(het.resname == ligand_resname)[0][sub["mask"]]] = True
        chosen = {"mask": mask} if mask.any() else None
    else:
        chosen = largest_ligand_by_resname(het)
    if chosen is None:
        return None

    lig = het.mask(chosen["mask"])
    heavy = lig.element != "H"
    lig_coords = lig.coords[heavy]
    lig_elems = lig.element[heavy]
    if len(lig_coords) == 0:
        return None

    pocket = extract_pocket(prep.protein, lig_coords, cutoff=cutoff)
    pocket_atoms = prep.protein.mask(pocket.atom_mask & ~prep.protein.is_hydrogen)
    if len(pocket_atoms) == 0:
        return None

    center = lig_coords.mean(axis=0) if pocket.n_residues == 0 else pocket.center
    pk_coords = pocket_atoms.coords - center
    pk_types = _elem_indices(pocket_atoms.element, POCKET_ELEM_TO_IDX)
    # optionally cap pocket atoms (keep nearest to ligand centroid) for CPU speed
    if pocket_max_atoms is not None and len(pk_coords) > pocket_max_atoms:
        d = np.linalg.norm(pk_coords - (lig_coords.mean(0) - center), axis=1)
        keep = np.argsort(d)[:pocket_max_atoms]
        pk_coords, pk_types = pk_coords[keep], pk_types[keep]

    smiles = None
    if sdf_mol is not None:
        from rdkit import Chem
        try:
            smiles = Chem.MolToSmiles(sdf_mol)
        except Exception:  # noqa: BLE001
            smiles = None

    return GenExample(
        pdb_id=parsed.pdb_id,
        ligand_types=_elem_indices(lig_elems, LIG_ELEM_TO_IDX),
        ligand_coords=lig_coords - center,
        pocket_types=pk_types,
        pocket_coords=pk_coords,
        center=np.asarray(center, dtype=float),
        smiles=smiles,
    )


def pad_batch(examples, which: str = "ligand"):
    """Pad a list of GenExamples to (B, maxN, ...) tensors with a boolean mask.

    which: 'ligand' or 'pocket'. Returns dict of numpy arrays:
      types (B,maxN) int, coords (B,maxN,3) float, mask (B,maxN) bool.
    """
    types_list = [getattr(e, f"{which}_types") for e in examples]
    coords_list = [getattr(e, f"{which}_coords") for e in examples]
    maxn = max(len(t) for t in types_list)
    b = len(examples)
    types = np.zeros((b, maxn), dtype=np.int64)
    coords = np.zeros((b, maxn, 3), dtype=np.float64)
    mask = np.zeros((b, maxn), dtype=bool)
    for i, (t, c) in enumerate(zip(types_list, coords_list)):
        n = len(t)
        types[i, :n] = t
        coords[i, :n] = c
        mask[i, :n] = True
    return {"types": types, "coords": coords, "mask": mask}


def decode_to_mol(types: np.ndarray, coords: np.ndarray):
    """Build an RDKit mol from generated (types, coords); perceive bonds from 3D.

    Returns (mol or None, flags). Validity is then checked by sanitization.
    """
    from rdkit import Chem
    from rdkit.Chem import RWMol
    from rdkit.Geometry import Point3D

    flags = ["bonds_perceived_from_coords"]
    rw = RWMol()
    kept = []
    for i, t in enumerate(types):
        sym = LIGAND_ELEMENTS[int(t)]
        if sym == "UNK":
            continue
        a = Chem.Atom(sym if len(sym) == 1 else sym.capitalize())
        rw.AddAtom(a)
        kept.append(i)
    if rw.GetNumAtoms() == 0:
        return None, [*flags, "no_valid_atoms"]
    conf = Chem.Conformer(rw.GetNumAtoms())
    for j, i in enumerate(kept):
        x, y, z = coords[i]
        conf.SetAtomPosition(j, Point3D(float(x), float(y), float(z)))
    mol = rw.GetMol()
    mol.AddConformer(conf, assignId=True)
    try:
        from rdkit.Chem import rdDetermineBonds
        rdDetermineBonds.DetermineBonds(mol, charge=0)
        Chem.SanitizeMol(mol)
        return mol, flags
    except Exception as e:  # noqa: BLE001
        return mol, [*flags, f"bond_perception_failed:{type(e).__name__}"]
