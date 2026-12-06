"""M6 tests: flow-matching variant, size prior, valence-aware validity decoder,
reflection/stereochemistry limitation, and the pocket-conditioning counterfactual
plumbing."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from esp_dti.dti_gen.diffusion import PocketConditionedDenoiser
from esp_dti.dti_gen.flow import PocketFlow
from esp_dti.dti_gen.generate import GenConfig, Generator, make_batch
from esp_dti.dti_gen.represent import (
    N_LIGAND_TYPES,
    GenExample,
    decode_to_mol,
    decode_to_mol_valence,
)
from esp_dti.dti_gen.size_prior import SizePrior


def _synth(nl=8, mp=30, seed=0):
    r = np.random.default_rng(seed)
    return GenExample("S", r.integers(1, 5, nl), r.normal(0, 1.5, (nl, 3)),
                      r.integers(1, 5, mp), r.normal(0, 6, (mp, 3)), np.zeros(3))


# ---- flow matching ----

def test_flow_loss_and_sample_finite():
    den = PocketConditionedDenoiser(feat_dim=16, hidden_dim=16, n_layers=2)
    flow = PocketFlow(den, timesteps=20)
    exs = [_synth(6, seed=1), _synth(7, seed=2)]
    batch = make_batch(exs, k=16, device="cpu")
    loss, parts = flow.loss(batch)
    assert torch.isfinite(loss) and "loss_coord" in parts
    coords, types = flow.sample(6, batch["pocket_types"][:1], batch["pocket_coords"][:1],
                                batch["pocket_mask"][:1], device="cpu", seed=0)
    assert coords.shape == (6, 3) and types.shape == (6,)
    assert np.isfinite(coords).all()
    assert np.abs(coords).max() < 50  # bounded by coord_clamp*coord_norm


def test_flow_generator_trains_and_reconstructs():
    exs = [_synth(6 + i % 3, 25, i) for i in range(5)]
    gen = Generator(GenConfig(method="flow", epochs=15, timesteps=20, feat_dim=16,
                              hidden_dim=16, n_layers=2, batch_size=3, device="cpu"))
    hist = gen.train(exs)
    assert hist[-1]["loss"] < hist[0]["loss"]
    coords, _ = gen.sample(exs[0], seed=1)
    assert coords.shape == (exs[0].n_ligand, 3)
    _, _, rmsd = gen.reconstruct(exs[0], start_t=12, seed=1)
    assert np.isfinite(rmsd) and rmsd >= 0


def test_unknown_method_rejected():
    with pytest.raises(ValueError, match="diffusion"):
        Generator(GenConfig(method="bogus"))


# ---- reflection / stereochemistry limitation (documented) ----

def test_denoiser_is_reflection_invariant_cannot_distinguish_enantiomers():
    """The EGNN uses only interatomic distances, so an improper rotation
    (reflection, det=-1) is treated exactly like a proper rotation:
    f(Mx) = M f(x), features unchanged. Consequence: the model cannot tell a
    molecule from its mirror image — a real stereochemistry/chirality limitation,
    asserted here so it is not mistaken for a bug."""
    torch.manual_seed(0)
    den = PocketConditionedDenoiser(feat_dim=16, hidden_dim=16, n_layers=2).eval()
    nl, mp = 6, 12
    zh = torch.randn(1, nl, N_LIGAND_TYPES)
    zx = torch.randn(1, nl, 3)
    lig_mask = torch.ones(1, nl, dtype=torch.bool)
    pt = torch.randint(0, 5, (1, mp))
    pc = torch.randn(1, mp, 3)
    pm = torch.ones(1, mp, dtype=torch.bool)
    tf = torch.tensor([0.3])

    mref = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))  # reflection, det = -1
    assert torch.det(mref) < 0

    ex1, eh1 = den(zh, zx, lig_mask, pt, pc, pm, tf)
    ex2, eh2 = den(zh, zx @ mref, lig_mask, pt, pc @ mref, pm, tf)
    assert torch.allclose(ex2, ex1 @ mref, atol=1e-4)  # reflects like a vector
    assert torch.allclose(eh2, eh1, atol=1e-4)          # features invariant


# ---- size prior ----

def test_size_prior_fit_and_sample():
    exs = [_synth(nl=6, mp=20, seed=0), _synth(nl=10, mp=40, seed=1),
           _synth(nl=14, mp=60, seed=2)]
    sp = SizePrior.fit(exs)
    assert sp.n_fit == 3
    # positive correlation in the data -> larger pocket predicts larger ligand
    assert sp.mean(60) > sp.mean(20)
    rng = np.random.default_rng(0)
    draws = [sp.sample(40, rng) for _ in range(50)]
    assert all(d >= 1 for d in draws)
    assert all(sp.n_min - 2 <= d <= sp.n_max + 2 for d in draws)


def test_size_prior_degenerate_single_example():
    sp = SizePrior.fit([_synth(nl=9, mp=25, seed=0)])
    assert sp.slope == 0.0  # no slope from one point
    assert sp.sample(25) == 9  # flat prior at the mean, resid handled


# ---- valence-aware validity decoder ----

def test_valence_decoder_beats_perception_on_jittered_geometry():
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from esp_dti.dti_gen.represent import LIG_ELEM_TO_IDX

    m = Chem.AddHs(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"))  # aspirin
    AllChem.EmbedMolecule(m, randomSeed=1)
    AllChem.MMFFOptimizeMolecule(m)
    m = Chem.RemoveHs(m)
    conf = m.GetConformer()
    types = np.array([LIG_ELEM_TO_IDX.get(a.GetSymbol().upper(), 0) for a in m.GetAtoms()])
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(m.GetNumAtoms())])
    coords = coords + np.random.default_rng(0).normal(0, 0.25, size=coords.shape)

    mol_v, flags_v = decode_to_mol_valence(types, coords)
    assert mol_v is not None
    assert "valence_aware_decoder" in flags_v
    assert not any("sanitize_failed" in f for f in flags_v)  # sanitizable graph
    # the M5 perception decoder is expected to fail on this fused-ring + jitter case
    _, flags_p = decode_to_mol(types, coords)
    assert any("failed" in f for f in flags_p)


def test_valence_decoder_handles_garbage_without_crashing():
    types = np.array([1, 2, 3, 4, 5, 6])
    coords = np.full((6, 3), 0.1)  # all atoms on top of each other
    mol, _flags = decode_to_mol_valence(types, coords)
    # must not raise; returns a mol or None, never partial garbage
    assert mol is None or mol.GetNumAtoms() >= 1


# ---- counterfactual plumbing ----

def test_reconstruct_cross_runs_for_both_pockets():
    exs = [_synth(6, 25, i) for i in range(3)]
    gen = Generator(GenConfig(epochs=8, timesteps=20, feat_dim=16, hidden_dim=16,
                              n_layers=2, batch_size=3, device="cpu"))
    gen.train(exs)
    _, _, r_self = gen.reconstruct_cross(exs[0], exs[0], start_t=12, seed=1)
    _, _, r_cross = gen.reconstruct_cross(exs[0], exs[1], start_t=12, seed=1)
    assert np.isfinite(r_self) and np.isfinite(r_cross)
    assert r_self >= 0 and r_cross >= 0
