"""Structural parsing for the generation track (M4).

No structural-biology library is available in this environment (no Biopython /
ProDy / OpenBabel), only RDKit. We therefore parse PDB/mmCIF-free with a small,
dependency-free, deterministic PDB parser into typed atom arrays, and handle the
small-molecule ligand through RDKit — from a provided SDF/MOL2 when available
(bond orders known) or, as a flagged fallback, by perceiving bonds from a PDB
HETATM block.

Design notes / honesty:
  * We parse the fixed-column PDB ATOM/HETATM format (columns per the PDB spec),
    not mmCIF. CrossDocked/PDBbind ship PDB + SDF/MOL2, which this covers.
  * Element is taken from columns 77-78 when present, else inferred from the atom
    name (flagged). Hydrogens are kept but can be dropped downstream.
  * altLoc and insertion codes are preserved so prep.py can resolve them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Elements we can infer from a 1-2 char atom-name prefix when column 77-78 blank.
_KNOWN_ELEMENTS = {
    "C", "N", "O", "S", "P", "H", "F", "CL", "BR", "I", "B", "SE", "ZN", "MG",
    "MN", "FE", "CA", "NA", "K", "CU", "NI", "CO", "CD", "HG",
}
_METALS = {"ZN", "MG", "MN", "FE", "CA", "NA", "K", "CU", "NI", "CO", "CD", "HG"}
_WATER_RESNAMES = {"HOH", "WAT", "DOD", "H2O"}


@dataclass
class AtomArray:
    """Columnar atom table for one structure (all arrays aligned, length N)."""
    record: np.ndarray          # 'ATOM' | 'HETATM'
    name: np.ndarray            # atom name, stripped
    altloc: np.ndarray          # altLoc char or ''
    resname: np.ndarray         # residue name, stripped
    chain: np.ndarray           # chain id
    resseq: np.ndarray          # residue sequence number (int)
    icode: np.ndarray           # insertion code or ''
    element: np.ndarray         # element symbol, upper-case
    coords: np.ndarray          # (N, 3) float64
    occupancy: np.ndarray       # (N,) float
    element_inferred: np.ndarray  # bool, True if guessed from atom name

    def __len__(self):
        return len(self.record)

    def mask(self, m) -> AtomArray:
        m = np.asarray(m, dtype=bool)
        return AtomArray(
            record=self.record[m], name=self.name[m], altloc=self.altloc[m],
            resname=self.resname[m], chain=self.chain[m], resseq=self.resseq[m],
            icode=self.icode[m], element=self.element[m], coords=self.coords[m],
            occupancy=self.occupancy[m], element_inferred=self.element_inferred[m],
        )

    @property
    def is_hetatm(self):
        return self.record == "HETATM"

    @property
    def is_water(self):
        return np.isin(self.resname, list(_WATER_RESNAMES))

    @property
    def is_metal(self):
        return np.isin(self.element, list(_METALS)) & self.is_hetatm

    @property
    def is_hydrogen(self):
        return self.element == "H"


@dataclass
class ParsedStructure:
    atoms: AtomArray
    pdb_id: str = ""
    resolution: float | None = None
    header_flags: list = field(default_factory=list)


def _infer_element(atom_name: str, raw_cols: str) -> tuple[str, bool]:
    col = raw_cols.strip().upper()
    if col and col in _KNOWN_ELEMENTS:
        return col, False
    nm = atom_name.strip().upper()
    # Two-letter element (metal/halogen) if the leading alpha prefix matches.
    for n in (2, 1):
        cand = "".join(ch for ch in nm[:n] if ch.isalpha())
        if cand in _KNOWN_ELEMENTS:
            return cand, True
    # default: first alpha char
    for ch in nm:
        if ch.isalpha():
            return ch, True
    return "X", True


def parse_pdb(text: str, pdb_id: str = "") -> ParsedStructure:
    """Parse ATOM/HETATM lines (and REMARK resolution) from PDB text."""
    records, names, altlocs, resnames, chains = [], [], [], [], []
    resseqs, icodes, elements, occs, coords, inferred = [], [], [], [], [], []
    resolution = None
    flags = []

    for line in text.splitlines():
        rec = line[:6].strip()
        if rec in ("ATOM", "HETATM"):
            if len(line) < 54:  # need at least through coordinates
                continue
            name = line[12:16].strip()
            element, inf = _infer_element(name, line[76:78] if len(line) >= 78 else "")
            try:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            try:
                resseq = int(line[22:26])
            except ValueError:
                resseq = -1
            try:
                occ = float(line[54:60]) if len(line) >= 60 and line[54:60].strip() else 1.0
            except ValueError:
                occ = 1.0
            records.append(rec)
            names.append(name)
            altlocs.append(line[16].strip())
            resnames.append(line[17:20].strip())
            chains.append(line[21].strip())
            resseqs.append(resseq)
            icodes.append(line[26].strip())
            elements.append(element)
            inferred.append(inf)
            occs.append(occ)
            coords.append((x, y, z))
        elif rec == "REMARK" and resolution is None and "RESOLUTION." in line:
            # take the first float AFTER the "RESOLUTION." marker (avoids the
            # REMARK record number, e.g. "REMARK   2 RESOLUTION.  2.10 ANGSTROMS")
            after = line.split("RESOLUTION.", 1)[1].replace("ANGSTROMS", "")
            for tok in after.split():
                try:
                    resolution = float(tok)
                    break
                except ValueError:
                    continue

    if not records:
        flags.append("no_atoms_parsed")
    atoms = AtomArray(
        record=np.array(records), name=np.array(names), altloc=np.array(altlocs),
        resname=np.array(resnames), chain=np.array(chains),
        resseq=np.array(resseqs, dtype=int), icode=np.array(icodes),
        element=np.array(elements), coords=np.array(coords, dtype=float).reshape(-1, 3),
        occupancy=np.array(occs, dtype=float), element_inferred=np.array(inferred, dtype=bool),
    )
    if atoms.element_inferred.any():
        flags.append(f"element_inferred:{int(atoms.element_inferred.sum())}")
    return ParsedStructure(atoms=atoms, pdb_id=pdb_id, resolution=resolution, header_flags=flags)


def parse_pdb_file(path: str, pdb_id: str = "") -> ParsedStructure:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return parse_pdb(fh.read(), pdb_id=pdb_id or path.split("/")[-1].split(".")[0])


# ---- ligand handling (RDKit) ----

def ligand_from_sdf(path: str):
    """Load the first molecule from an SDF/MOL file (bond orders known). Returns RDKit Mol."""
    from rdkit import Chem

    suppl = Chem.SDMolSupplier(path, removeHs=False, sanitize=True)
    for mol in suppl:
        if mol is not None:
            return mol
    return None


def ligand_from_pdb_block(block: str, add_hs: bool = False):
    """Perceive a small-molecule ligand from a PDB HETATM block via RDKit.

    Bonds/orders are PERCEIVED from 3D coordinates (rdDetermineBonds), so the
    result is flagged as perceived — prefer ligand_from_sdf when an SDF exists.
    Returns (mol or None, flags list).
    """
    from rdkit import Chem

    flags = ["bonds_perceived_from_coords"]
    mol = Chem.MolFromPDBBlock(block, removeHs=not add_hs, sanitize=False, proximityBonding=False)
    if mol is None:
        return None, ["pdb_block_unpar;"] + flags
    try:
        from rdkit.Chem import rdDetermineBonds

        conn = Chem.Mol(mol)
        rdDetermineBonds.DetermineBonds(conn, charge=0)
        Chem.SanitizeMol(conn)
        return conn, flags
    except Exception as e:  # noqa: BLE001 - perception can fail on odd ligands
        return None, [f"bond_perception_failed:{type(e).__name__}"] + flags
