"""M5 generative-baseline tests: representation, E(3)-equivariance, diffusion
schedule/sampling stability, Generator train/sample/reconstruct, and eval."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from esp_dti.dti_gen.diffusion import (
    PocketConditionedDenoiser,
    PocketDiffusion,
    cosine_beta_schedule,
)
from esp_dti.dti_gen.egnn import EGNN, build_adjacency
from esp_dti.dti_gen.eval_gen import (
    evaluate_samples,
    geometry_metrics,
    pocket_containment,
)
from esp_dti.dti_gen.generate import GenConfig, Generator, make_batch
from esp_dti.dti_gen.represent import (
    N_LIGAND_TYPES,
    GenExample,
    decode_to_mol,
    pad_batch,
)


def _synth(nl=8, mp=30, seed=0):
    r = np.random.default_rng(seed)
    return GenExample("S", r.integers(1, 5, nl), r.normal(0, 1.5, (nl, 3)),
                      r.integers(1, 5, mp), r.normal(0, 6, (mp, 3)), np.zeros(3))


# ---- representation ----

def test_pad_batch_shapes_and_mask():
    exs = [_synth(6, seed=1), _synth(9, seed=2)]
    b = pad_batch(exs, "ligand")
    assert b["types"].shape == (2, 9) and b["coords"].shape == (2, 9, 3)
    assert b["mask"][0].sum() == 6 and b["mask"][1].sum() == 9


def test_decode_to_mol_runs():
    # a small methane-ish tetrahedral carbon cluster
    coords = np.array([[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0], [0, 0, 1.5]], dtype=float)
    types = np.array([1, 1, 1, 1])  # all carbon
    mol, flags = decode_to_mol(types, coords)
    assert "bonds_perceived_from_coords" in flags
    # may or may not sanitize, but must not raise and must build atoms
    assert mol is None or mol.GetNumAtoms() == 4


# ---- EGNN equivariance (the key correctness property) ----

def test_egnn_rotation_equivariance():
    torch.manual_seed(0)
    net = EGNN(feat_dim=16, hidden_dim=16, n_layers=3).eval()
    n = 10
    h = torch.randn(1, n, 16)
    x = torch.randn(1, n, 3)
    mask = torch.ones(1, n, dtype=torch.bool)
    movable = torch.ones(1, n, dtype=torch.bool)
    adj = build_adjacency(mask)

    # random rotation
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    t = torch.tensor([3.0, -2.0, 1.0])

    h1, x1 = net(h, x, adj, movable)
    h2, x2 = net(h, x @ q + t, adj, movable)   # rotate+translate input
    # coords should be equivariant: f(Rx+t) == R f(x) + t
    assert torch.allclose(x2, x1 @ q + t, atol=1e-4)
    # features should be invariant
    assert torch.allclose(h2, h1, atol=1e-4)


def test_denoiser_rotation_equivariance():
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

    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]

    ex1, eh1 = den(zh, zx, lig_mask, pt, pc, pm, tf)
    ex2, eh2 = den(zh, zx @ q, lig_mask, pt, pc @ q, pm, tf)
    assert torch.allclose(ex2, ex1 @ q, atol=1e-4)   # coord noise rotates
    assert torch.allclose(eh2, eh1, atol=1e-4)        # type noise invariant


# ---- diffusion ----

def test_cosine_schedule_valid():
    betas = cosine_beta_schedule(100)
    assert len(betas) == 100
    assert (betas > 0).all() and (betas < 1).all()


def test_diffusion_loss_and_sample_finite():
    den = PocketConditionedDenoiser(feat_dim=16, hidden_dim=16, n_layers=2)
    diff = PocketDiffusion(den, timesteps=30)
    exs = [_synth(6, seed=1), _synth(7, seed=2)]
    batch = make_batch(exs, k=16, device="cpu")
    loss, parts = diff.loss(batch)
    assert torch.isfinite(loss) and "loss_coord" in parts
    coords, types = diff.sample(6, batch["pocket_types"][:1], batch["pocket_coords"][:1],
                                batch["pocket_mask"][:1], device="cpu", seed=0)
    assert coords.shape == (6, 3) and types.shape == (6,)
    assert np.isfinite(coords).all()
    assert np.abs(coords).max() < 50  # stabilized, physical range


# ---- generator ----

def test_generator_trains_and_reconstructs():
    exs = [_synth(6 + i % 3, 25, i) for i in range(5)]
    gen = Generator(GenConfig(epochs=15, timesteps=40, feat_dim=16, hidden_dim=16,
                              n_layers=2, batch_size=3, device="cpu"))
    hist = gen.train(exs)
    assert hist[-1]["loss"] < hist[0]["loss"]   # learning happens
    coords, _ = gen.sample(exs[0], seed=1)
    assert coords.shape == (exs[0].n_ligand, 3)
    _, _, rmsd = gen.reconstruct(exs[0], start_t=20, seed=1)
    assert np.isfinite(rmsd) and rmsd >= 0


# ---- evaluation ----

def test_geometry_metrics_clash_detection():
    coords = np.array([[0, 0, 0], [0.3, 0, 0], [5, 0, 0]], dtype=float)  # first pair clashes
    g = geometry_metrics(coords)
    assert g["n_atoms"] == 3 and g["clash_rate"] > 0
    assert g["min_pair_dist"] < 0.9


def test_pocket_containment_bounds():
    ex = _synth(5, 20, 0)
    inside = np.zeros((4, 3))                 # at origin -> inside
    assert pocket_containment(inside, ex) == 1.0
    outside = np.full((4, 3), 1000.0)         # far -> outside
    assert pocket_containment(outside, ex) == 0.0


def test_evaluate_samples_aggregates():
    ex = _synth(6, 20, 0)
    samples = [(np.random.default_rng(s).normal(0, 1.5, (6, 3)),
                np.array([1, 1, 2, 3, 1, 4])) for s in range(3)]
    out = evaluate_samples(samples, ex)
    assert out["n_samples"] == 3 and "validity_rate" in out
    assert "mean_pocket_containment" in out
