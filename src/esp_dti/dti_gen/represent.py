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

# Single-bond covalent radii (Å, Cordero et al. 2008) and conservative neutral
# max valences, used by the valence-aware decoder (M6). Valences are capped at
# values RDKit sanitizes for a *neutral* atom so a single-bonded skeleton is
# almost always sanitizable; hypervalent S/P ligands are allowed their higher
# default valences.
COVALENT_RADII = {"C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "F": 0.57,
                  "P": 1.07, "CL": 1.02, "BR": 1.20, "I": 1.39, "B": 0.84}
MAX_VALENCE = {"C": 4, "N": 3, "O": 2, "S": 6, "F": 1, "P": 5, "CL": 1,
               "BR": 1, "I": 1, "B": 3}


@dataclass
class GenExample:
    pdb_id: str
    ligand_types: np.ndarray      # (N,) int into LIGAND_ELEMENTS
    ligand_coords: np.ndarray     # (N,3) float, pocket-centered
    pocket_types: np.ndarray      # (M,) int into POCKET_ELEMENTS
    pocket_coords: np.ndarray     # (M,3) float, pocket-centered
    center: np.ndarray            # (3,) original pocket centroid
    smiles: str | None = None
    bond_types: np.ndarray | None = None  # (N,N) int into BOND_TYPES (M11), or None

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


def build_gen_example_bonds(parsed, *, template_mol, resname, cutoff: float = 8.0,
                            pocket_max_atoms: int | None = 600,
                            bond_sanity: float = 2.4) -> GenExample | None:
    """Build a bond-annotated GenExample from a crystal complex (M11).

    Ligand *coordinates and elements* come from the PDB (so they are in the
    crystal frame, aligned with the pocket); ligand *bonds* come from a template
    mol (the component's CCD ideal SDF, which carries authoritative bond orders).
    Crystal ligands are stored in canonical CCD atom order, so bonds transfer by
    position — guarded by an element-order check (:func:`bond_matrix_from_template`)
    and then by a distance check: every transferred bond must join two atoms
    within ``bond_sanity`` Å in the real coordinates, which rejects any wrong
    correspondence (e.g. a same-element transposition). Everything is centered on
    the pocket centroid.

    Returns None if the ligand/pocket is empty, the template cannot be matched,
    or a transferred bond fails the distance sanity check."""
    from esp_dti.dti_gen.bonds import bond_matrix_from_template
    from esp_dti.structural.pocket import extract_pocket
    from esp_dti.structural.prep import largest_ligand_by_resname, prep_structure

    if template_mol is None:
        return None
    prep = prep_structure(parsed.atoms, drop_hydrogens=True)
    het = prep.ligand_candidates
    cand = het.mask(het.resname == resname)
    if len(cand) == 0:
        return None
    sub = largest_ligand_by_resname(cand)
    lig = cand.mask(sub["mask"])
    heavy = ~lig.is_hydrogen
    lig_coords = lig.coords[heavy]
    lig_elems = [e.upper() for e in lig.element[heavy]]
    if len(lig_coords) == 0:
        return None

    try:
        lig_types, bm = bond_matrix_from_template(template_mol, lig_elems)
    except ValueError:
        return None
    # distance sanity: a correct bond joins atoms within a covalent-plausible range
    for i in range(len(lig_coords)):
        for j in range(i + 1, len(lig_coords)):
            if bm[i, j] > 0 and float(np.linalg.norm(lig_coords[i] - lig_coords[j])) > bond_sanity:
                return None

    pocket = extract_pocket(prep.protein, lig_coords, cutoff=cutoff)
    pocket_atoms = prep.protein.mask(pocket.atom_mask & ~prep.protein.is_hydrogen)
    if len(pocket_atoms) == 0:
        return None

    center = lig_coords.mean(axis=0) if pocket.n_residues == 0 else pocket.center
    pk_coords = pocket_atoms.coords - center
    pk_types = _elem_indices(pocket_atoms.element, POCKET_ELEM_TO_IDX)
    if pocket_max_atoms is not None and len(pk_coords) > pocket_max_atoms:
        d = np.linalg.norm(pk_coords - (lig_coords.mean(0) - center), axis=1)
        keep = np.argsort(d)[:pocket_max_atoms]
        pk_coords, pk_types = pk_coords[keep], pk_types[keep]

    from rdkit import Chem
    try:
        smiles = Chem.MolToSmiles(template_mol)
    except Exception:  # noqa: BLE001
        smiles = None

    return GenExample(
        pdb_id=parsed.pdb_id, ligand_types=lig_types, ligand_coords=lig_coords - center,
        pocket_types=pk_types, pocket_coords=pk_coords,
        center=np.asarray(center, dtype=float), smiles=smiles, bond_types=bm,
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


def decode_to_mol_valence(types: np.ndarray, coords: np.ndarray, *, tol: float = 0.45):
    """Valence-aware point-cloud → RDKit mol (M6 improved decoder).

    Instead of RDKit's geometry bond perception (which fails on noisy generated
    clouds because over-/under-bonded atoms break valence), build connectivity
    *by construction*: propose covalent bonds by distance, then add them greedily
    shortest-first while respecting a conservative per-element max valence, keep
    the largest connected fragment, and sanitize. This guarantees a valence-legal
    graph whenever any bond survives.

    Honest scope: bonds are assigned as **single** (orders are not perceived from
    geometry), so this measures *connectivity validity* — a sanitizable molecular
    graph — not correct bond orders or the true molecule. Returns (mol or None,
    flags)."""
    from rdkit import Chem
    from rdkit.Chem import RWMol
    from rdkit.Geometry import Point3D

    flags = ["valence_aware_decoder", "bond_orders_not_perceived"]
    syms, kept = [], []
    for i, t in enumerate(types):
        sym = LIGAND_ELEMENTS[int(t)]
        if sym != "UNK" and sym in COVALENT_RADII:
            syms.append(sym)
            kept.append(i)
    n = len(syms)
    if n == 0:
        return None, [*flags, "no_valid_atoms"]

    pts = np.asarray(coords)[kept]
    radii = np.array([COVALENT_RADII[s] for s in syms])
    maxval = [MAX_VALENCE[s] for s in syms]

    # candidate bonds: distance under summed covalent radii + tolerance
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1))
    cand = []
    for i in range(n):
        for j in range(i + 1, n):
            cutoff = radii[i] + radii[j] + tol
            if 0.4 < dist[i, j] <= cutoff:
                cand.append((dist[i, j] / (radii[i] + radii[j]), i, j))
    cand.sort()

    used = [0] * n
    bonds = []
    for _ratio, i, j in cand:
        if used[i] < maxval[i] and used[j] < maxval[j]:
            bonds.append((i, j))
            used[i] += 1
            used[j] += 1

    rw = RWMol()
    for s in syms:
        rw.AddAtom(Chem.Atom(s if len(s) == 1 else s.capitalize()))
    for i, j in bonds:
        rw.AddBond(i, j, Chem.BondType.SINGLE)
    conf = Chem.Conformer(n)
    for k in range(n):
        x, y, z = pts[k]
        conf.SetAtomPosition(k, Point3D(float(x), float(y), float(z)))
    mol = rw.GetMol()
    mol.AddConformer(conf, assignId=True)

    # keep the largest connected fragment (drop stray unbonded atoms)
    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    except Exception:  # noqa: BLE001
        frags = [mol]
    if not frags:
        return None, [*flags, "no_fragment"]
    mol = max(frags, key=lambda m: m.GetNumAtoms())
    if mol.GetNumAtoms() < n:
        flags.append(f"kept_largest_fragment:{mol.GetNumAtoms()}/{n}")
    try:
        Chem.SanitizeMol(mol)
        return mol, flags
    except Exception as e:  # noqa: BLE001
        return mol, [*flags, f"sanitize_failed:{type(e).__name__}"]
