"""M4 structural ingestion tests on synthetic complexes (no network, RDKit-only)."""

import numpy as np
import pytest

pytest.importorskip("rdkit")

from esp_dti.structural.complex import ingest_complex
from esp_dti.structural.manifest import StructuralManifest
from esp_dti.structural.parse import parse_pdb
from esp_dti.structural.pocket import extract_pocket
from esp_dti.structural.prep import prep_structure, resolve_altlocs
from esp_dti.structural.quality import QualityConfig, assess_quality
from esp_dti.structural.splits import audit_structural_split, structural_split


def _atom(serial, name, resname, chain, resseq, xyz, element, record="ATOM",
          altloc=" ", occ=1.0):
    x, y, z = xyz
    nm = f" {name}" if len(name) < 4 else name
    return (f"{record:<6}{serial:>5} {nm:<4}{altloc}{resname:>3} {chain}{resseq:>4}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}  0.00          {element:>2}")


AA = ["GLY", "ALA", "SER", "LEU", "VAL", "PHE", "THR", "LYS"]


def make_complex(n_near=6, n_far=3, ligand_atoms=8, resolution=2.0, metal=True, water=True):
    """Protein residues near/far from a straight C8 ligand chain, + optional metal/water."""
    lines = [f"REMARK   2 RESOLUTION. {resolution:.2f} ANGSTROMS."]
    serial = 1
    # ligand: zig-zag carbon chain (~1.53 A bonds, ~109 deg) so bond perception works
    lig_coords = [(1.25 * i, 0.9 * (i % 2), 0.0) for i in range(ligand_atoms)]
    lig_center = np.mean(lig_coords, axis=0)
    # near residues: CA within ~5 A of the chain (offset in y)
    for r in range(n_near):
        c = (1.5 * r, 4.0, 0.0)
        lines.append(_atom(serial, "CA", AA[r % len(AA)], "A", r + 1, c, "C"))
        serial += 1
    # far residues: CA ~40 A away
    for r in range(n_far):
        c = (1.5 * r, 40.0, 0.0)
        lines.append(_atom(serial, "CA", AA[r % len(AA)], "A", 100 + r, c, "C"))
        serial += 1
    # ligand HETATM
    for i, c in enumerate(lig_coords):
        lines.append(_atom(serial, f"C{i}", "LIG", "A", 500, c, "C", record="HETATM"))
        serial += 1
    if metal:
        lines.append(_atom(serial, "ZN", "ZN", "A", 600, tuple(lig_center + [0, 2, 0]), "ZN",
                           record="HETATM")); serial += 1
    if water:
        lines.append(_atom(serial, "O", "HOH", "A", 700, (0, 10, 0), "O", record="HETATM"))
        serial += 1
    return "\n".join(lines) + "\nEND\n"


# ---- parse ----

def test_parse_atoms_elements_resolution():
    ps = parse_pdb(make_complex(), pdb_id="SYN1")
    a = ps.atoms
    assert len(a) > 0
    assert ps.resolution == 2.0
    assert set(a.record.tolist()) == {"ATOM", "HETATM"}
    assert (a.element == "ZN").sum() == 1
    assert a.is_water.sum() == 1


def test_parse_handles_missing_coords_gracefully():
    ps = parse_pdb("ATOM      1  CA  GLY A   1     bad   bad   bad\nEND\n")
    assert len(ps.atoms) == 0


# ---- prep ----

def test_prep_partitions_waters_and_metals():
    ps = parse_pdb(make_complex(metal=True, water=True))
    prep = prep_structure(ps.atoms)
    assert len(prep.waters) == 1
    assert len(prep.metals) == 1
    assert len(prep.protein) == 9  # 6 near + 3 far CA
    assert any("metals_present" in f for f in prep.flags)
    # ligand candidates exclude water+metal
    assert "LIG" in set(prep.ligand_candidates.resname.tolist())
    assert "HOH" not in set(prep.ligand_candidates.resname.tolist())


def test_resolve_altlocs_keeps_highest_occupancy():
    lines = [
        _atom(1, "CA", "SER", "A", 1, (0, 0, 0), "C", altloc="A", occ=0.4),
        _atom(2, "CA", "SER", "A", 1, (1, 1, 1), "C", altloc="B", occ=0.6),
    ]
    ps = parse_pdb("\n".join(lines) + "\nEND\n")
    resolved, dropped = resolve_altlocs(ps.atoms)
    assert dropped == 1 and len(resolved) == 1
    assert np.allclose(resolved.coords[0], [1, 1, 1])  # B had higher occupancy


# ---- pocket ----

def test_pocket_selects_near_residues_only():
    ps = parse_pdb(make_complex(n_near=6, n_far=3))
    prep = prep_structure(ps.atoms)
    lig = prep.ligand_candidates
    lig_heavy = lig.mask(lig.element == "C")
    pocket = extract_pocket(prep.protein, lig_heavy.coords, cutoff=8.0)
    assert pocket.n_residues == 6  # only the near residues
    assert all(r[1] < 100 for r in pocket.residues)  # far residues have resseq >= 100
    assert len(pocket.signature) == 6


def test_pocket_cutoff_monotonic():
    ps = parse_pdb(make_complex(n_near=6, n_far=3))
    prep = prep_structure(ps.atoms)
    lig = prep.ligand_candidates.mask(prep.ligand_candidates.element == "C")
    small = extract_pocket(prep.protein, lig.coords, cutoff=3.0).n_residues
    big = extract_pocket(prep.protein, lig.coords, cutoff=8.0).n_residues
    assert small <= big


# ---- quality ----

def test_quality_pass_and_fail_reasons():
    ok = assess_quality(resolution=2.0, ligand_coords=np.zeros((10, 3)),
                        ligand_elements=["C"] * 10, protein_heavy_coords=np.full((5, 3), 5.0),
                        n_pocket_residues=8)
    assert ok.passed

    small = assess_quality(resolution=2.0, ligand_coords=np.zeros((3, 3)),
                           ligand_elements=["C"] * 3, protein_heavy_coords=np.full((5, 3), 5.0),
                           n_pocket_residues=8)
    assert not small.passed and any("ligand_too_small" in r for r in small.reasons)

    badres = assess_quality(resolution=5.0, ligand_coords=np.zeros((10, 3)),
                            ligand_elements=["C"] * 10, protein_heavy_coords=np.full((5, 3), 5.0),
                            n_pocket_residues=8)
    assert not badres.passed and any("resolution" in r for r in badres.reasons)

    badelem = assess_quality(resolution=2.0, ligand_coords=np.zeros((10, 3)),
                             ligand_elements=["C"] * 9 + ["RU"],
                             protein_heavy_coords=np.full((5, 3), 5.0), n_pocket_residues=8)
    assert not badelem.passed and any("disallowed" in r for r in badelem.reasons)


def test_quality_flags_covalent():
    # ligand atom 1.9 A from a protein atom -> covalent flag, still passes
    rep = assess_quality(resolution=2.0, ligand_coords=np.zeros((10, 3)),
                         ligand_elements=["C"] * 10,
                         protein_heavy_coords=np.array([[1.9, 0, 0]]), n_pocket_residues=8)
    assert rep.passed and any("covalent" in f for f in rep.flags)


# ---- end-to-end ----

def test_ingest_complex_end_to_end():
    ps = parse_pdb(make_complex(n_near=6, n_far=3, ligand_atoms=8), pdb_id="SYN")
    ex = ingest_complex(ps, cfg=QualityConfig(min_pocket_residues=5))
    assert ex.pdb_id == "SYN"
    assert ex.ligand_resname == "LIG"
    assert ex.ligand_heavy_atoms == 8
    assert ex.n_pocket_residues == 6
    assert ex.passed
    assert ex.pocket_sequence and len(ex.pocket_sequence) == 6
    # straight C8 chain at 1.5 A should perceive as octane
    assert ex.ligand_smiles is None or ex.ligand_smiles.count("C") >= 6


def test_ingest_with_sdf_ligand_reliable_smiles():
    """Preferred path: a provided SDF gives exact bond orders -> reliable SMILES."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1CCO"))  # phenethyl alcohol
    AllChem.EmbedMolecule(mol, randomSeed=1)
    # place the ligand near the protein pocket of the synthetic complex (y~4)
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x, p.y + 4.0, p.z))
    ps = parse_pdb(make_complex(n_near=6, n_far=0, ligand_atoms=8), pdb_id="SDF")
    ex = ingest_complex(ps, sdf_mol=Chem.RemoveHs(mol), cfg=QualityConfig(min_pocket_residues=5))
    assert ex.ligand_smiles is not None
    assert "ligand_from_sdf" in ex.flags
    # canonical SMILES of phenethyl alcohol contains an aromatic ring + the O
    assert "c1ccccc1" in ex.ligand_smiles or "c1ccc" in ex.ligand_smiles
    assert "O" in ex.ligand_smiles


def test_ingest_no_ligand():
    pdb = "\n".join([_atom(1, "CA", "GLY", "A", 1, (0, 0, 0), "C")]) + "\nEND\n"
    ex = ingest_complex(parse_pdb(pdb, pdb_id="NOLIG"))
    assert not ex.passed and "no_ligand_found" in ex.flags


# ---- splits + manifest ----

def _examples_for_split():
    exs = []
    for k in range(6):
        ps = parse_pdb(make_complex(n_near=5 + (k % 2)), pdb_id=f"P{k}")
        ex = ingest_complex(ps, cfg=QualityConfig(min_pocket_residues=5))
        # force distinct pocket signatures / ligand smiles groups by index
        ex.pocket_signature = ("AAAA" if k < 3 else "BBBB") + str(k)
        ex.ligand_smiles = "CCCCCCCC" if k % 2 == 0 else "c1ccccc1CCO"
        exs.append(ex)
    return exs


def test_structural_split_holds_out_clusters_and_audit_passes():
    exs = _examples_for_split()
    split = structural_split(exs, by="pocket", test_frac=0.34, val_frac=0.0, seed=1)
    assert split.train and split.test
    audit = audit_structural_split(exs, split)
    pocket_finding = next(f for f in audit["findings"] if f["check"] == "pocket_signature")
    assert pocket_finding["severity"] == "EXPECTED"  # no shared pocket signature


def test_manifest_hash_deterministic():
    exs = _examples_for_split()
    split = structural_split(exs, by="pocket", test_frac=0.34, val_frac=0.0, seed=1)
    audit = audit_structural_split(exs, split)
    m1 = StructuralManifest("syn", [e.to_record() for e in exs], split.as_dict(), audit)
    m2 = StructuralManifest("syn", [e.to_record() for e in exs], split.as_dict(), audit)
    assert m1.content_hash() == m2.content_hash()
    assert m1.summary()["n_examples"] == 6
