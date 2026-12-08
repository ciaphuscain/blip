"""C4 / BG1-BG4 tests: the multimodal conditioning stack, by the properties the BG0
audit specified. These prove CORRECTNESS, not generation value (value needs GPU
convergence runs and is not claimed): permutation-equivariance and chirality-
sensitivity of the mol encoder; E(3)-invariance of the pocket encoder and of the
fused conditioning; padding-masking in fusion; PMC being NON-inert (a contrastive
step moves the conditioning the generator would consume); PMM calibration, its refusal
to be read as affinity, and leakage-safe negatives."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from esp_dti.dti_blipgen.encoders import MolGraphEncoder, ProtStructEncoder
from esp_dti.dti_blipgen.fusion import FusionTransformer
from esp_dti.dti_blipgen.pmc import PMCHead
from esp_dti.dti_blipgen.pmm import PMMHead
from esp_dti.dti_blipgen.tokens import (
    ATOM_FEAT_DIM,
    atom_feature_matrix,
    bond_index_and_attr,
    mol_graph_tokens,
)


def _mol(smiles):
    from rdkit import Chem
    return Chem.MolFromSmiles(smiles)


# ---- tokens ----

def test_atom_features_shape_and_chirality_sign_flips_for_enantiomer():
    la = _mol("C[C@H](N)C(=O)O")       # L-alanine
    da = _mol("C[C@@H](N)C(=O)O")      # D-alanine (mirror)
    fa, fd = atom_feature_matrix(la), atom_feature_matrix(da)
    assert fa.shape == (la.GetNumAtoms(), ATOM_FEAT_DIM)
    # the chirality channel (last column) differs between enantiomers
    assert not np.allclose(fa[:, -1], fd[:, -1])
    assert np.allclose(fa[:, :-1], fd[:, :-1])   # everything else identical


def test_bond_index_is_symmetric_directed():
    ei, ea = bond_index_and_attr(_mol("CCO"))
    assert ei.shape[0] == 2
    assert ei.shape[1] == ea.shape[0]
    assert ei.shape[1] % 2 == 0          # both directions present


# ---- MolGraphEncoder ----

def _graph_tensors(mol):
    af, ei, ea = mol_graph_tokens(mol)
    return (torch.tensor(af), torch.tensor(ei), torch.tensor(ea))


def test_mol_encoder_shapes():
    enc = MolGraphEncoder(d_model=32, n_layers=2)
    af, ei, ea = _graph_tensors(_mol("CC(=O)Nc1ccc(O)cc1"))
    node, graph = enc(af, ei, ea)
    assert node.shape == (af.shape[0], 32)
    assert graph.shape == (32,)


def test_mol_encoder_is_permutation_equivariant():
    torch.manual_seed(0)
    enc = MolGraphEncoder(d_model=32, n_layers=2).eval()
    mol = _mol("CC(=O)Nc1ccc(O)cc1")
    af, ei, ea = _graph_tensors(mol)
    with torch.no_grad():
        node, graph = enc(af, ei, ea)
        n = af.shape[0]
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(1))
        inv = torch.argsort(perm)
        af2 = af[perm]
        ei2 = inv[ei]                     # relabel edge endpoints
        node2, graph2 = enc(af2, ei2, ea)
    assert torch.allclose(node2, node[perm], atol=1e-5)
    assert torch.allclose(graph2, graph, atol=1e-5)   # graph pooling permutation-invariant


def test_mol_encoder_is_chirality_sensitive():
    torch.manual_seed(0)
    enc = MolGraphEncoder(d_model=32, n_layers=2).eval()
    with torch.no_grad():
        _, g_l = enc(*_graph_tensors(_mol("C[C@H](N)C(=O)O")))
        _, g_d = enc(*_graph_tensors(_mol("C[C@@H](N)C(=O)O")))
    assert not torch.allclose(g_l, g_d, atol=1e-4)    # enantiomers encode differently


# ---- ProtStructEncoder ----

def test_pocket_encoder_is_e3_invariant():
    torch.manual_seed(0)
    enc = ProtStructEncoder(d_model=32, n_layers=2).eval()
    g = torch.Generator().manual_seed(3)
    types = torch.randint(0, 5, (12,), generator=g)
    coords = torch.randn(12, 3, generator=g)
    a = torch.tensor(0.6)
    R = torch.tensor([[torch.cos(a), -torch.sin(a), 0.0],
                      [torch.sin(a), torch.cos(a), 0.0], [0.0, 0.0, 1.0]])
    tr = torch.tensor([2.0, -1.0, 0.5])
    with torch.no_grad():
        t1 = enc(types, coords)
        t2 = enc(types, coords @ R.T + tr)
    assert torch.allclose(t1, t2, atol=1e-4)


# ---- FusionTransformer ----

def test_fusion_ignores_padding():
    torch.manual_seed(0)
    fz = FusionTransformer(d_model=32, n_heads=4, n_layers=2, dropout=0.0).eval()
    g = torch.Generator().manual_seed(2)
    real = torch.randn(1, 5, 32, generator=g)
    mod = torch.zeros(1, 5, dtype=torch.long)
    with torch.no_grad():
        _, pooled_a = fz(real, mod)
        pad = torch.randn(1, 3, 32, generator=g)
        tokens = torch.cat([real, pad], dim=1)
        mod2 = torch.zeros(1, 8, dtype=torch.long)
        kpm = torch.tensor([[False] * 5 + [True] * 3])
        _, pooled_b = fz(tokens, mod2, key_padding_mask=kpm)
    assert torch.allclose(pooled_a, pooled_b, atol=1e-5)


def test_fused_conditioning_is_invariant_to_pocket_rotation():
    """Encoder (invariant) + fusion (no coords) => conditioning unchanged by rotation,
    so conditioning the coordinate net on it cannot break equivariance."""
    torch.manual_seed(0)
    penc = ProtStructEncoder(d_model=32, n_layers=2).eval()
    fz = FusionTransformer(d_model=32, n_heads=4, n_layers=2, dropout=0.0).eval()
    g = torch.Generator().manual_seed(5)
    types = torch.randint(0, 5, (10,), generator=g)
    coords = torch.randn(10, 3, generator=g)
    R = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    with torch.no_grad():
        tok1 = penc(types, coords).unsqueeze(0)
        tok2 = penc(types, coords @ R.T + 3.0).unsqueeze(0)
        mod = torch.ones(1, 10, dtype=torch.long)
        _, c1 = fz(tok1, mod)
        _, c2 = fz(tok2, mod)
    assert torch.allclose(c1, c2, atol=1e-4)


# ---- PMC: must be NON-inert ----

def test_pmc_is_not_inert_contrastive_step_moves_conditioning():
    torch.manual_seed(0)
    pmc = PMCHead(prot_dim=16, mol_dim=16, proj_dim=8)
    g = torch.Generator().manual_seed(7)
    prot = torch.randn(4, 16, generator=g)
    mol = torch.randn(4, 16, generator=g)
    cond_before = pmc.condition(prot).detach().clone()
    opt = torch.optim.SGD(pmc.parameters(), lr=0.5)
    out = pmc(prot, mol)
    loss = pmc.clip_loss(out["similarity"])
    opt.zero_grad()
    loss.backward()
    # the protein projector (which produces the conditioning) must receive gradient
    assert pmc.proj_prot[0].weight.grad is not None
    assert pmc.proj_prot[0].weight.grad.abs().sum() > 0
    opt.step()
    cond_after = pmc.condition(prot)
    assert not torch.allclose(cond_before, cond_after, atol=1e-5)


# ---- PMM ----

def test_pmm_probability_in_range_and_not_affinity():
    torch.manual_seed(0)
    pmm = PMMHead(d_model=16)
    p = pmm.match_probability(torch.randn(5, 16))
    assert p.shape == (5,)
    assert bool((p >= 0).all()) and bool((p <= 1).all())
    assert pmm.is_affinity is False
    with pytest.raises(NotImplementedError):
        pmm.as_affinity(p)


def test_pmm_negative_pairs_are_leakage_safe():
    ids = [10, 10, 11, 12, 12]
    pairs = PMMHead.make_negative_pairs(ids, seed=0)
    assert pairs  # at least some cross-complex negatives exist
    for pi, mi in pairs:
        assert ids[pi] != ids[mi]        # never a within-complex (true) pair


def test_pmm_hard_negative_shapes():
    sim = torch.randn(4, 4)
    pi, mi = PMMHead.mine_hard_negatives(sim)
    assert pi.shape == (4,) and mi.shape == (4,)
    assert bool((pi != mi).all())        # never selects the diagonal (true) partner
