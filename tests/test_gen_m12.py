"""M12 tests: data-scale dataset plumbing — manifest parsing, build-report on
missing files, Bemis-Murcko scaffold split + leakage audit, dataset stats,
Generator checkpoint save/load, and device-aware Generator construction.

Self-contained: synthetic ligands from SMILES via RDKit, no network / real PDB."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from esp_dti.dti_gen.bonds import bond_matrix_from_mol
from esp_dti.dti_gen.dataset import (
    GenSplit,
    audit_split,
    build_dataset,
    dataset_stats,
    load_manifest,
    murcko_scaffold,
    scaffold_split,
)
from esp_dti.dti_gen.generate import GenConfig, Generator
from esp_dti.dti_gen.represent import GenExample


def _mol_with_coords(smiles, seed=1):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(m)
    return Chem.RemoveHs(m)


def _synth(smiles, mp=16, seed=0):
    from rdkit import Chem
    mol = _mol_with_coords(smiles, seed=seed)
    coords, types, bm = bond_matrix_from_mol(mol)
    r = np.random.default_rng(seed)
    pcoords = coords.mean(0) + r.normal(0, 5, (mp, 3))
    return GenExample(f"PDB{seed}", types, coords, r.integers(1, 5, mp), pcoords,
                      np.zeros(3), smiles=Chem.MolToSmiles(mol), bond_types=bm)


# ---- manifest + build report ----

def test_load_manifest_parses_and_uppercases(tmp_path):
    p = tmp_path / "m.txt"
    p.write_text("1abc:sti\n# comment\n2DEF:btn\n\n")
    assert load_manifest(p) == [("1ABC", "STI"), ("2DEF", "BTN")]


def test_build_dataset_reports_missing_files_without_crashing(tmp_path):
    (tmp_path / "pdb").mkdir()
    (tmp_path / "sdf").mkdir()
    man = tmp_path / "m.txt"
    man.write_text("9ZZZ:XYZ\n")
    examples, report = build_dataset(tmp_path, man)
    assert examples == []
    assert report[0]["status"] == "missing_files"


# ---- scaffold split + leakage audit ----

def test_murcko_scaffold_ring_vs_acyclic():
    assert murcko_scaffold("c1ccccc1CCN") is not None       # has a ring system
    assert murcko_scaffold("CCCCCC") in (None, "")           # acyclic → no scaffold


def test_scaffold_split_is_leakage_free():
    # distinct ring scaffolds so clusters are separable
    smis = ["c1ccccc1C", "c1ccncc1C", "c1ccc2ccccc2c1C", "C1CCCCC1C",
            "c1ccccc1CC", "c1ccncc1CC", "c1ccc2ccccc2c1CC", "C1CCCCC1CC"]
    exs = [_synth(s, seed=i) for i, s in enumerate(smis)]
    split = scaffold_split(exs, val_frac=0.25, test_frac=0.25, seed=0)
    audit = audit_split(exs, split)
    assert audit["passed"]
    assert all(f["severity"] == "OK" for f in audit["findings"])
    assert audit["n_train"] + audit["n_val"] + audit["n_test"] == len(exs)


def test_audit_detects_deliberate_scaffold_leak():
    # two molecules with the SAME scaffold placed on both sides of the boundary
    a = _synth("c1ccccc1CC", seed=1)
    b = _synth("c1ccccc1CCC", seed=2)   # same benzene scaffold as a
    exs = [a, b]
    leaked = GenSplit(train=[0], val=[], test=[1], meta={"type": "manual"})
    audit = audit_split(exs, leaked)
    assert not audit["passed"]
    assert any(f["check"] == "scaffold" and f["severity"] == "CRITICAL"
               for f in audit["findings"])


def test_acyclic_duplicate_ligands_never_split_across_boundary():
    # two copies of the SAME acyclic ligand (no Murcko scaffold): must cluster by
    # exact SMILES so they can never leak across the train/test boundary.
    exs = [_synth("CC(=O)O", seed=1), _synth("CC(=O)O", seed=2),
           _synth("c1ccccc1C", seed=3), _synth("c1ccncc1C", seed=4)]
    for seed in range(8):
        split = scaffold_split(exs, val_frac=0.25, test_frac=0.25, seed=seed)
        assert audit_split(exs, split)["passed"], f"leak at seed {seed}"


def test_dataset_stats_counts_ligands_and_scaffolds():
    exs = [_synth("c1ccccc1C", seed=0), _synth("c1ccncc1C", seed=1),
           _synth("c1ccccc1C", seed=2)]
    st = dataset_stats(exs)
    assert st["n_examples"] == 3
    assert st["n_distinct_ligands"] == 2        # two unique SMILES
    assert st["ligand_atoms_min"] >= 1


# ---- checkpointing + device ----

def test_checkpoint_save_load_reproduces_sample(tmp_path):
    exs = [_synth("CC(=O)O", seed=i) for i in range(4)]
    g = Generator(GenConfig(method="bonds", epochs=8, timesteps=15, feat_dim=16,
                            hidden_dim=16, n_layers=2, batch_size=2, device="cpu"))
    g.train(exs)
    c1, t1, b1 = g.sample_bonds(exs[0], n_atoms=exs[0].n_ligand, seed=3)
    ckpt = tmp_path / "ck.pt"
    g.save(ckpt)
    g2 = Generator.load(ckpt)
    c2, t2, b2 = g2.sample_bonds(exs[0], n_atoms=exs[0].n_ligand, seed=3)
    assert np.allclose(c1, c2) and (t1 == t2).all() and (b1 == b2).all()
    assert g2.size_prior is not None


def test_generator_resolves_auto_device():
    from esp_dti.common.device import resolve_device
    g = Generator(GenConfig(method="bonds", epochs=1, timesteps=5, feat_dim=8,
                            hidden_dim=8, n_layers=1, device="auto"))
    assert g.device == resolve_device("auto")
    # model parameters live on the resolved device
    assert next(g.model.parameters()).device.type == g.device.split(":")[0]
