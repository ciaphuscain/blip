"""M11 tests: bond representation, bond-aware decoder (real RDKit validity),
the pairwise bond head's E(3) invariance, and the joint bond-diffusion Generator.

Fixtures are synthetic or built from SMILES via RDKit — no network / real PDB."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from esp_dti.dti_gen.bond_diffusion import BondConditionedDenoiser, PocketBondDiffusion
from esp_dti.dti_gen.bonds import (
    BOND_TYPES,
    N_BOND_TYPES,
    bond_matrix_from_mol,
    bond_matrix_from_template,
    decode_with_bonds,
)
from esp_dti.dti_gen.generate import GenConfig, Generator, make_batch
from esp_dti.dti_gen.represent import N_LIGAND_TYPES, GenExample


def _mol_with_coords(smiles, seed=1):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(m)
    return Chem.RemoveHs(m)


def _bonded_synth(smiles="CC(=O)O", mp=20, seed=0):
    """A GenExample whose ligand is a real molecule (coords+types+bonds) and whose
    pocket is random context around it."""
    from rdkit import Chem
    mol = _mol_with_coords(smiles, seed=seed)
    coords, types, bm = bond_matrix_from_mol(mol)
    r = np.random.default_rng(seed)
    pcoords = coords.mean(0) + r.normal(0, 5, (mp, 3))
    return GenExample("S", types, coords, r.integers(1, 5, mp), pcoords,
                      np.zeros(3), smiles=Chem.MolToSmiles(mol), bond_types=bm)


# ---- bond representation ----

def test_bond_matrix_roundtrip_recovers_double_bond():
    from rdkit import Chem
    mol = _mol_with_coords("CC(=O)O")  # acetic acid: has a C=O double bond
    coords, types, bm = bond_matrix_from_mol(mol)
    assert bm.shape == (len(types), len(types))
    assert (bm == bm.T).all()                       # symmetric
    assert (bm == 2).any()                          # a double bond exists
    mol2, flags = decode_with_bonds(types, coords, bm)
    assert mol2 is not None and not any("sanitize_failed" in f for f in flags)
    # canonical SMILES round-trips
    assert Chem.MolToSmiles(mol2) == Chem.MolToSmiles(Chem.MolFromSmiles("CC(=O)O"))


def test_decode_recovers_aromatic_ring():
    from rdkit import Chem
    mol = _mol_with_coords("c1ccccc1")  # benzene
    coords, types, bm = bond_matrix_from_mol(mol)
    # stored in Kekulé form (alternating single/double), not the AROMATIC class
    assert (bm == BOND_TYPES.index("single")).any()
    assert (bm == BOND_TYPES.index("double")).any()
    assert not (bm == BOND_TYPES.index("aromatic")).any()
    mol2, flags = decode_with_bonds(types, coords, bm)
    assert mol2 is not None and not any("sanitize_failed" in f for f in flags)
    # RDKit perceives aromaticity on decode -> round-trips to benzene
    assert Chem.MolToSmiles(mol2) == Chem.MolToSmiles(Chem.MolFromSmiles("c1ccccc1"))
    assert any(a.GetIsAromatic() for a in mol2.GetAtoms())


def test_decode_recovers_fused_aromatic_n_heterocycle():
    """Carbazole-type NH heterocycles are exactly the case that fails when bonds
    are stored as AROMATIC; Kekulé storage must let them sanitize."""
    from rdkit import Chem
    mol = _mol_with_coords("c1ccc2c(c1)[nH]c1ccccc12")  # carbazole
    coords, types, bm = bond_matrix_from_mol(mol)
    mol2, flags = decode_with_bonds(types, coords, bm)
    assert mol2 is not None and not any("sanitize_failed" in f for f in flags)
    assert (Chem.MolToSmiles(mol2, isomericSmiles=False)
            == Chem.MolToSmiles(Chem.MolFromSmiles("c1ccc2c(c1)[nH]c1ccccc12")))


def test_valence_filter_drops_overvalent_bonds_and_keeps_real_molecule():
    from rdkit import Chem
    # a real molecule is valence-consistent -> valence-aware decode reproduces it
    mol = _mol_with_coords("CC(=O)O")
    coords, types, bm = bond_matrix_from_mol(mol)
    m_v, flags_v = decode_with_bonds(types, coords, bm, valence_aware=True)
    assert "valence_aware" in flags_v and not any("dropped" in f for f in flags_v)
    assert Chem.MolToSmiles(m_v) == Chem.MolToSmiles(Chem.MolFromSmiles("CC(=O)O"))

    # an over-connected fluorine (F wants valence 1) must have its extra bonds pruned
    # 3 atoms: F(0)-C(1)-O(2) with F double-bonded to both neighbours (impossible)
    t = np.array([5, 1, 3])  # F, C, O
    c = np.array([[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0]], dtype=float)
    over = np.array([[0, 2, 2], [2, 0, 2], [2, 2, 0]], dtype=np.int64)  # all double
    _m_bad_raw, f_raw = decode_with_bonds(t, c, over, valence_aware=False)
    assert any("sanitize_failed" in f for f in f_raw)          # invalid as-is
    m_ok, f_ok = decode_with_bonds(t, c, over, valence_aware=True)
    assert any("bonds_dropped" in f for f in f_ok)             # pruning happened
    assert m_ok is not None and not any("sanitize_failed" in f for f in f_ok)


def test_decode_with_no_bonds_gives_disconnected_atoms_not_crash():
    types = np.array([1, 1, 2])
    coords = np.array([[0, 0, 0], [3, 0, 0], [6, 0, 0]], dtype=float)
    bm = np.zeros((3, 3), dtype=np.int64)
    mol, _flags = decode_with_bonds(types, coords, bm, largest_fragment=False)
    assert mol is None or mol.GetNumAtoms() == 3


def test_largest_fragment_keeps_biggest_connected_piece():
    from rdkit import Chem
    # two disconnected pieces: ethane (C-C) and a lone O
    types = np.array([1, 1, 3])  # C, C, O
    coords = np.array([[0, 0, 0], [1.5, 0, 0], [8, 0, 0]], dtype=float)
    bm = np.zeros((3, 3), dtype=np.int64)
    bm[0, 1] = bm[1, 0] = 1
    mol, flags = decode_with_bonds(types, coords, bm, largest_fragment=True)
    assert mol is not None and mol.GetNumAtoms() == 2        # ethane kept, O dropped
    assert any(f.startswith("fragments:") for f in flags)
    assert Chem.MolToSmiles(mol) == Chem.MolToSmiles(Chem.MolFromSmiles("CC"))


# ---- template bond transfer (M11 crystal-complex path) ----

def test_bond_matrix_from_template_matches_and_rejects():
    from esp_dti.dti_gen.represent import LIGAND_ELEMENTS
    mol = _mol_with_coords("CC(=O)O")
    _coords, types, bm = bond_matrix_from_mol(mol)
    target_elems = [LIGAND_ELEMENTS[int(t)] for t in types]
    t2, bm2 = bond_matrix_from_template(mol, target_elems)
    assert (bm2 == bm).all() and (t2 == types).all()
    # wrong length and wrong element both raise
    with pytest.raises(ValueError):
        bond_matrix_from_template(mol, target_elems[:-1])
    bad = list(target_elems); bad[0] = "N" if bad[0] != "N" else "C"
    with pytest.raises(ValueError):
        bond_matrix_from_template(mol, bad)


# ---- pairwise bond head: shapes + symmetry + E(3) invariance ----

def test_bond_denoiser_shapes_and_symmetry():
    torch.manual_seed(0)
    den = BondConditionedDenoiser(feat_dim=16, hidden_dim=16, n_layers=2).eval()
    nl, mp = 5, 8
    zh = torch.randn(1, nl, N_LIGAND_TYPES)
    zx = torch.randn(1, nl, 3)
    ze = torch.randn(1, nl, nl, N_BOND_TYPES)
    lm = torch.ones(1, nl, dtype=torch.bool)
    pt = torch.randint(0, 5, (1, mp)); pc = torch.randn(1, mp, 3)
    pm = torch.ones(1, mp, dtype=torch.bool); tf = torch.tensor([0.3])
    ex, eh, ee = den(zh, zx, ze, lm, pt, pc, pm, tf)
    assert ex.shape == (1, nl, 3) and eh.shape == (1, nl, N_LIGAND_TYPES)
    assert ee.shape == (1, nl, nl, N_BOND_TYPES)
    assert torch.allclose(ee, ee.transpose(1, 2), atol=1e-6)  # symmetric in pairs


def test_bond_head_is_e3_invariant():
    """Bond-type prediction uses node features (invariant) and pairwise distances
    (invariant), so a rotation+translation+reflection of all coordinates must
    leave the predicted bond noise unchanged."""
    torch.manual_seed(0)
    den = BondConditionedDenoiser(feat_dim=16, hidden_dim=16, n_layers=2).eval()
    nl, mp = 5, 8
    zh = torch.randn(1, nl, N_LIGAND_TYPES)
    zx = torch.randn(1, nl, 3)
    ze = torch.randn(1, nl, nl, N_BOND_TYPES); ze = 0.5 * (ze + ze.transpose(1, 2))
    lm = torch.ones(1, nl, dtype=torch.bool)
    pt = torch.randint(0, 5, (1, mp)); pc = torch.randn(1, mp, 3)
    pm = torch.ones(1, mp, dtype=torch.bool); tf = torch.tensor([0.3])

    q, _ = torch.linalg.qr(torch.randn(3, 3))
    q = q * torch.det(q).sign()                       # proper rotation
    refl = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))  # add a reflection
    m = q @ refl
    shift = torch.randn(3)

    _, _, ee1 = den(zh, zx, ze, lm, pt, pc, pm, tf)
    _, _, ee2 = den(zh, zx @ m + shift, ze, lm, pt, pc @ m + shift, pm, tf)
    assert torch.allclose(ee1, ee2, atol=1e-4)


# ---- joint bond diffusion ----

def test_bond_diffusion_loss_finite_and_sample_shapes():
    torch.manual_seed(0)
    den = BondConditionedDenoiser(feat_dim=16, hidden_dim=16, n_layers=2)
    model = PocketBondDiffusion(den, timesteps=20)
    exs = [_bonded_synth("CC(=O)O", seed=1), _bonded_synth("CCO", seed=2)]
    batch = make_batch(exs, k=16, device="cpu", with_bonds=True)
    assert batch["e0"].shape[-1] == N_BOND_TYPES
    loss, parts = model.loss(batch)
    assert torch.isfinite(loss) and "loss_bond" in parts
    nl = exs[0].n_ligand
    coords, types, bmat = model.sample(nl, batch["pocket_types"][:1],
                                       batch["pocket_coords"][:1],
                                       batch["pocket_mask"][:1], device="cpu", seed=0)
    assert coords.shape == (nl, 3) and types.shape == (nl,)
    assert bmat.shape == (nl, nl)
    assert (bmat == bmat.T).all()                     # symmetric
    assert (np.diag(bmat) == 0).all()                 # no self-bonds


def test_bond_generator_trains_and_samples_molecule():
    exs = [_bonded_synth("CC(=O)O", seed=i) for i in range(4)]
    gen = Generator(GenConfig(method="bonds", epochs=20, timesteps=20, feat_dim=16,
                              hidden_dim=16, n_layers=2, batch_size=2, device="cpu"))
    hist = gen.train(exs)
    assert hist[-1]["loss"] < hist[0]["loss"]
    coords, types, bmat = gen.sample_bonds(exs[0], seed=1)
    assert coords.shape == (exs[0].n_ligand, 3)
    assert bmat.shape == (exs[0].n_ligand, exs[0].n_ligand)
    # decoding must not raise (validity itself is not guaranteed from 4 synth mols)
    mol, _flags = decode_with_bonds(types, coords, bmat)
    assert mol is None or mol.GetNumAtoms() >= 1


def test_reconstruct_bonds_low_noise_stays_near_seed():
    # Reconstruction at a low noise level must keep the sample close to the seed
    # molecule (the viable "pose denoising" mode); high noise is free to diverge.
    exs = [_bonded_synth("CC(=O)O", seed=i) for i in range(4)]
    gen = Generator(GenConfig(method="bonds", epochs=20, timesteps=20, feat_dim=16,
                              hidden_dim=16, n_layers=2, batch_size=2, device="cpu"))
    gen.train(exs)
    ex = exs[0]
    c_lo, t_lo, bm_lo = gen.reconstruct_bonds(ex, start_t=2, seed=7)
    c_hi, t_hi, _ = gen.reconstruct_bonds(ex, start_t=20, seed=7)
    assert c_lo.shape == (ex.n_ligand, 3)
    assert bm_lo.shape == (ex.n_ligand, ex.n_ligand)
    rmsd_lo = float(np.sqrt(((c_lo - ex.ligand_coords) ** 2).sum(1).mean()))
    rmsd_hi = float(np.sqrt(((c_hi - ex.ligand_coords) ** 2).sum(1).mean()))
    # low-noise reconstruction tracks the seed; more noise moves further away
    assert rmsd_lo < rmsd_hi
    assert (t_lo != ex.ligand_types).mean() <= (t_hi != ex.ligand_types).mean()


def test_reconstruct_bonds_requires_bonds_and_seed_matrix():
    diff = Generator(GenConfig(method="diffusion", epochs=1, timesteps=5, feat_dim=16,
                               hidden_dim=16, n_layers=2, device="cpu"))
    with pytest.raises(ValueError, match="method='bonds'"):
        diff.reconstruct_bonds(_bonded_synth(seed=0), start_t=2)
    gen = Generator(GenConfig(method="bonds", epochs=1, timesteps=5, feat_dim=16,
                              hidden_dim=16, n_layers=2, device="cpu"))
    ex = _bonded_synth(seed=0)
    ex.bond_types = None
    with pytest.raises(ValueError, match="no bond_types"):
        gen.reconstruct_bonds(ex, start_t=2)


def test_sample_bonds_requires_bonds_method():
    gen = Generator(GenConfig(method="diffusion", epochs=1, timesteps=5, feat_dim=16,
                              hidden_dim=16, n_layers=2, device="cpu"))
    with pytest.raises(ValueError, match="method='bonds'"):
        gen.sample_bonds(_bonded_synth(seed=0))


def test_make_batch_without_bonds_has_no_e0():
    exs = [_bonded_synth("CCO", seed=0)]
    batch = make_batch(exs, k=16, device="cpu", with_bonds=False)
    assert "e0" not in batch
