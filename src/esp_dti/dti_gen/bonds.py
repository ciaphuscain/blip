"""Bond representation + bond-aware decoding for generation (M11).

M5/M6 diffused atom positions + types and then *guessed* connectivity, giving at
best single-bond graphs (bond orders never recovered). M11 makes bonds a
first-class generated variable: the model emits a bond-type for every atom pair,
so decoding produces a real molecule with double/triple/aromatic bonds — the
change that makes generated output *chemistry* rather than a point cloud.

Vocabulary (index 0 = "no bond", so an N×N bond matrix is mostly zeros):

    0 none   1 single   2 double   3 triple   4 aromatic

`bond_matrix_from_mol` reads the ground-truth bonds from an RDKit mol in its own
heavy-atom order (so coords, types, and bonds all share one indexing).
`decode_with_bonds` builds an RDKit molecule from generated (types, coords,
bond-matrix) and sanitizes it — validity here is *real* RDKit validity, not the
connectivity-only check of M6.
"""

from __future__ import annotations

import numpy as np

from esp_dti.dti_gen.represent import (
    COVALENT_RADII,
    LIG_ELEM_TO_IDX,
    LIGAND_ELEMENTS,
    MAX_VALENCE,
)

BOND_TYPES = ["none", "single", "double", "triple", "aromatic"]
N_BOND_TYPES = len(BOND_TYPES)

_RDKIT_BOND_NAME = {  # RDKit BondType name -> our index
    "SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3, "AROMATIC": 4,
}


def _rdkit_bondtype(idx: int):
    from rdkit.Chem import BondType
    return {1: BondType.SINGLE, 2: BondType.DOUBLE, 3: BondType.TRIPLE,
            4: BondType.AROMATIC}[idx]


def heavy_atoms_from_mol(mol):
    """Return (coords (N,3), element symbols (N,), rdkit indices) for heavy atoms
    of a mol that carries a 3D conformer."""
    conf = mol.GetConformer()
    coords, elems, idxs = [], [], []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() <= 1:
            continue
        i = a.GetIdx()
        p = conf.GetAtomPosition(i)
        coords.append([p.x, p.y, p.z])
        elems.append(a.GetSymbol().upper())
        idxs.append(i)
    return np.asarray(coords, dtype=float), np.asarray(elems), idxs


def bond_matrix_from_mol(mol) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground-truth (coords, type_idx, bond_matrix) for a mol's heavy atoms.

    bond_matrix is (N,N) symmetric int over BOND_TYPES; coords/types are aligned
    to the same heavy-atom order. Atoms outside LIGAND_ELEMENTS are dropped.

    Aromatic rings are stored in **Kekulé form** (alternating single/double), not
    as the AROMATIC class: a molecule built from aromatic bond flags often cannot
    be re-kekulized by RDKit when a ring carries a pyrrole-type N-H (e.g. indole,
    carbazole), so sanitization fails on otherwise-valid molecules. Storing the
    Kekulé orders and letting RDKit *perceive* aromaticity on decode (the standard
    approach in EDM/MiDi-style generators) avoids that failure. The AROMATIC class
    is kept in the vocabulary and honored by the decoder as a fallback for a bond
    that genuinely cannot be kekulized."""
    coords, elems, idxs = heavy_atoms_from_mol(mol)
    keep = [k for k, e in enumerate(elems) if e in LIG_ELEM_TO_IDX and e != "UNK"]
    coords = coords[keep]
    elems = elems[keep]
    rd_idx = [idxs[k] for k in keep]
    pos = {ri: k for k, ri in enumerate(rd_idx)}          # rdkit idx -> row

    from rdkit import Chem
    src = mol
    try:                                                  # prefer Kekulé bond orders
        kek = Chem.Mol(mol)
        Chem.Kekulize(kek, clearAromaticFlags=True)
        src = kek
    except Exception:  # noqa: BLE001 - non-kekulizable: fall back to as-is (aromatic kept)
        src = mol

    n = len(keep)
    bm = np.zeros((n, n), dtype=np.int64)
    for b in src.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in pos and j in pos:
            t = _RDKIT_BOND_NAME.get(b.GetBondType().name, 1)
            bm[pos[i], pos[j]] = bm[pos[j], pos[i]] = t
    types = np.array([LIG_ELEM_TO_IDX[e] for e in elems], dtype=np.int64)
    return coords, types, bm


def bond_matrix_from_template(template_mol, target_elements):
    """Map a template mol's bonds onto a target heavy-atom ordering.

    RCSB crystal structures (PDB) hold ligand atoms in the canonical CCD order,
    the same order as the component's CCD *ideal* SDF, but the PDB gives no bond
    orders. This transfers the template's authoritative bonds onto the PDB's
    in-frame atoms by position, after verifying the two heavy-atom element
    sequences agree element-by-element (a necessary guard against a wrong
    template). Same-element transpositions, which that guard cannot catch, are
    caught downstream by the interatomic-distance sanity check in
    :func:`esp_dti.dti_gen.represent.build_gen_example_bonds`.

    Returns (type_idx (N,), bond_matrix (N,N)); raises ValueError on any
    element-order mismatch."""
    _, types, bm = bond_matrix_from_mol(template_mol)
    tmpl = [LIGAND_ELEMENTS[int(t)] for t in types]   # filtered, same order as bm
    tgt = [e.upper() for e in target_elements]
    if len(tmpl) != len(tgt):
        raise ValueError(f"atom count mismatch: template {len(tmpl)} vs target {len(tgt)}")
    if tmpl != tgt:
        raise ValueError("heavy-atom element order mismatch between template and target")
    return types, bm


def _bond_valence(t: int) -> int:
    """Valence contribution of a bond type (aromatic approximated as 1)."""
    return {1: 1, 2: 2, 3: 3, 4: 1}.get(t, 0)


def _valence_filter(kept, type_idx, coords, bm):
    """Greedy valence-aware bond assembly: add the generated bonds shortest-first,
    accepting each (at its generated order, else a lower one) only while both atoms
    stay within their neutral max valence. Deterministic. For a valence-consistent
    input (a real molecule) every true bond fits, so the graph is reproduced
    exactly; for an over-connected generated sample the excess bonds are dropped,
    which is a standard decode-time valence correction (cf. EDM/MiDi)."""
    cand = []
    for a in range(len(kept)):
        for b in range(a + 1, len(kept)):
            i, j = kept[a], kept[b]
            t = int(bm[i, j]) if (i < bm.shape[0] and j < bm.shape[1]) else 0
            if t > 0:
                d = float(np.linalg.norm(coords[i] - coords[j]))
                cand.append((d, i, j, t))
    cand.sort()
    used = {i: 0 for i in kept}
    maxval = {i: MAX_VALENCE.get(LIGAND_ELEMENTS[int(type_idx[i])], 4) for i in kept}
    accepted, dropped = [], 0
    for _d, i, j, t in cand:
        placed = False
        for order in (t, *range(t - 1, 0, -1)):      # try generated order, then lower
            v = _bond_valence(order)
            if used[i] + v <= maxval[i] and used[j] + v <= maxval[j]:
                accepted.append((i, j, order))
                used[i] += v
                used[j] += v
                placed = True
                break
        if not placed:
            dropped += 1
    return accepted, dropped


def _geometry_bonds(kept, type_idx, coords, bm, tol: float = 0.45):
    """Geometry-driven connectivity with generated bond *orders*.

    Connectivity is proposed from 3D distance (a pair bonds when it is within the
    summed covalent radii + ``tol``), exactly as the M6 valence-aware decoder does,
    so the molecule is connected by construction from the generated coordinates.
    Each such geometric bond then takes its *order* from the generated bond matrix
    (single/double/triple where the model predicted one, capped by remaining
    valence; single otherwise). Bonds are added shortest-first, valence-limited.

    This is the hybrid that makes generation viable: the generator reliably places
    atoms in space (M5/M6), so connectivity should come from that geometry, while
    the bond head contributes the orders it is good for — rather than asking the
    pairwise head to invent the entire N*N connectivity (which collapses to a
    disconnected cloud at small data scale)."""
    syms = {i: LIGAND_ELEMENTS[int(type_idx[i])] for i in kept}
    usable = [i for i in kept if syms[i] in COVALENT_RADII]
    pts = {i: np.asarray(coords[i], dtype=float) for i in usable}
    cand = []
    for a in range(len(usable)):
        for b in range(a + 1, len(usable)):
            i, j = usable[a], usable[b]
            d = float(np.linalg.norm(pts[i] - pts[j]))
            cutoff = COVALENT_RADII[syms[i]] + COVALENT_RADII[syms[j]] + tol
            if 0.4 < d <= cutoff:
                cand.append((d / (COVALENT_RADII[syms[i]] + COVALENT_RADII[syms[j]]), i, j, d))
    cand.sort()
    used = {i: 0 for i in kept}
    maxval = {i: MAX_VALENCE.get(syms[i], 4) for i in kept}
    accepted = []
    for _ratio, i, j, _d in cand:
        rem = min(maxval[i] - used[i], maxval[j] - used[j])
        if rem <= 0:
            continue
        want = int(bm[i, j]) if (i < bm.shape[0] and j < bm.shape[1]) else 0
        want = want if want in (1, 2, 3) else 1          # default single; orders from matrix
        order = min(want, rem)
        accepted.append((i, j, order))
        used[i] += order
        used[j] += order
    return accepted, 0


def decode_with_bonds(type_idx, coords, bond_matrix, *, sanitize: bool = True,
                      valence_aware: bool = True, largest_fragment: bool = True,
                      connectivity: str = "matrix", tol: float = 0.45):
    """Build an RDKit mol from generated atoms + an explicit bond matrix.

    Returns (mol or None, flags). With ``valence_aware`` (default), bonds are
    assembled shortest-first subject to per-atom max valence (:func:`_valence_filter`),
    which corrects the over-connected atoms a generator produces without changing a
    valence-consistent molecule; set it False to place every generated bond as-is.
    ``connectivity`` chooses where bonds come from. "matrix" (default) takes the
    whole bond graph from the generated bond matrix — exact for a real molecule, so
    it is the right choice for the round-trip representation check, but at small data
    scale a sampled matrix is too sparse and the molecule falls apart. "geometry"
    instead proposes connectivity from the generated 3D coordinates (covalent-radius
    distances, as in M6) and reads only bond *orders* from the matrix — the hybrid
    that yields connected sampled molecules (see :func:`_geometry_bonds`).

    With ``largest_fragment`` (default), the single largest connected component is
    returned after sanitization — a generated graph can fall into several pieces,
    and the molecule is its largest fragment (the M6 convention); a ``fragments:k``
    flag records how many pieces there were. A connected input (a real molecule) is
    one fragment, so this is a no-op for it. Sanitization (optional) certifies real
    chemical validity. Atoms typed UNK are dropped and their bonds ignored."""
    from rdkit import Chem
    from rdkit.Chem import RWMol
    from rdkit.Geometry import Point3D

    flags = ["bond_aware_decoder"]
    type_idx = np.asarray(type_idx)
    coords = np.asarray(coords, dtype=float)
    bm = np.asarray(bond_matrix)
    kept = [i for i, t in enumerate(type_idx) if LIGAND_ELEMENTS[int(t)] != "UNK"]
    if not kept:
        return None, [*flags, "no_valid_atoms"]

    rw = RWMol()
    row = {}
    for i in kept:
        sym = LIGAND_ELEMENTS[int(type_idx[i])]
        row[i] = rw.AddAtom(Chem.Atom(sym if len(sym) == 1 else sym.capitalize()))

    if connectivity == "geometry":
        flags.append("geometry_connectivity")
        bonds, _ = _geometry_bonds(kept, type_idx, coords, bm, tol=tol)
    elif valence_aware:
        flags.append("valence_aware")
        accepted, dropped = _valence_filter(kept, type_idx, coords, bm)
        if dropped:
            flags.append(f"bonds_dropped:{dropped}")
        bonds = accepted
    else:
        bonds = []
        for a in range(len(kept)):
            for b in range(a + 1, len(kept)):
                i, j = kept[a], kept[b]
                t = int(bm[i, j]) if (i < bm.shape[0] and j < bm.shape[1]) else 0
                if t > 0:
                    bonds.append((i, j, t))

    n_arom = 0
    for i, j, t in bonds:
        rw.AddBond(row[i], row[j], _rdkit_bondtype(t))
        if t == 4:
            rw.GetAtomWithIdx(row[i]).SetIsAromatic(True)
            rw.GetAtomWithIdx(row[j]).SetIsAromatic(True)
            n_arom += 1
    if n_arom:
        flags.append(f"aromatic_bonds:{n_arom}")

    conf = Chem.Conformer(rw.GetNumAtoms())
    for i in kept:
        x, y, z = coords[i]
        conf.SetAtomPosition(row[i], Point3D(float(x), float(y), float(z)))
    mol = rw.GetMol()
    mol.AddConformer(conf, assignId=True)
    if not sanitize:
        return mol, [*flags, "unsanitized"]
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:  # noqa: BLE001
        return mol, [*flags, f"sanitize_failed:{type(e).__name__}"]

    if largest_fragment:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        if len(frags) > 1:
            flags.append(f"fragments:{len(frags)}")
            mol = max(frags, key=lambda m: m.GetNumAtoms())
    return mol, flags
