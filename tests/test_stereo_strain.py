"""C2 / BG7 tests: chirality representability + strain-constraint behaviour.

Chirality: the signed-volume pseudoscalar is rotation/translation invariant but
reflection-antisymmetric and non-zero on a chiral arrangement — so it DISTINGUISHES a
molecule from its mirror image, which the squared-distance features the EGNN uses
cannot (they are reflection-invariant). That contrast is the "fails on the plain
feature, passes with the parity feature" acceptance pair.

Strain: the exotic-substructure filter flags known-implausible motifs, and the opt-in
constrained sampler never increases the exotic rate relative to the unconstrained
baseline (it can only reject, never add)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from esp_dti.dti_gen.chem_filters import exotic_hits, has_exotic
from esp_dti.dti_gen.stereo import parity_node_feature, signed_volume


def _rot_z(a):
    c, s = float(np.cos(a)), float(np.sin(a))
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
                        dtype=torch.float32)


# ---- chirality: the parity feature distinguishes mirror images ----

def test_signed_volume_is_rotation_invariant_reflection_antisymmetric():
    g = torch.Generator().manual_seed(0)
    v1, v2, v3 = (torch.randn(3, generator=g) for _ in range(3))
    sv = signed_volume(v1, v2, v3)
    assert sv.abs() > 1e-3  # generic triple is chiral (non-coplanar)
    R = _rot_z(0.9)
    sv_rot = signed_volume(v1 @ R.T, v2 @ R.T, v3 @ R.T)
    assert torch.allclose(sv, sv_rot, atol=1e-5)          # rotation-invariant
    # reflection (flip z) negates it — the parity signal
    F = torch.diag(torch.tensor([1.0, 1.0, -1.0]))
    sv_ref = signed_volume(v1 @ F.T, v2 @ F.T, v3 @ F.T)
    assert torch.allclose(sv_ref, -sv, atol=1e-5)


def test_parity_feature_distinguishes_enantiomers_where_distance_cannot():
    # a chiral centre: one node bonded to 4 neighbours in a tetrahedron
    x = torch.tensor([[[0.0, 0.0, 0.0],
                       [1.0, 1.0, 1.0],
                       [1.0, -1.0, -1.0],
                       [-1.0, 1.0, -1.0],
                       [-1.0, -1.0, 1.0]]])
    bond = torch.zeros(1, 5, 5, dtype=torch.bool)
    bond[0, 0, 1:] = True
    bond[0, 1:, 0] = True
    mask = torch.ones(1, 5, dtype=torch.bool)
    pf = parity_node_feature(x, bond, mask)
    assert pf[0, 0, 0].abs() > 1e-3                        # non-zero at the centre

    # mirror image (flip z): the PARITY feature flips sign (distinguishes)...
    xm = x.clone()
    xm[..., 2] *= -1
    pfm = parity_node_feature(xm, bond, mask)
    assert torch.allclose(pfm[0, 0, 0], -pf[0, 0, 0], atol=1e-5)
    assert not torch.allclose(pfm[0, 0, 0], pf[0, 0, 0], atol=1e-3)

    # ...whereas the EGNN's feature (pairwise squared distance) is identical for the
    # mirror image — it is reflection-invariant and cannot tell them apart.
    d = (x[0, 0:1] - x[0, 1:]).pow(2).sum(-1)
    dm = (xm[0, 0:1] - xm[0, 1:]).pow(2).sum(-1)
    assert torch.allclose(d, dm, atol=1e-6)


def test_parity_feature_zero_without_enough_neighbours():
    x = torch.randn(1, 4, 3)
    bond = torch.zeros(1, 4, 4, dtype=torch.bool)
    bond[0, 0, 1] = bond[0, 1, 0] = True      # degree < 3 everywhere
    pf = parity_node_feature(x, bond, torch.ones(1, 4, dtype=torch.bool))
    assert torch.allclose(pf, torch.zeros_like(pf))


# ---- strain filter ----

def test_exotic_filter_flags_known_motifs_and_clears_normal():
    from rdkit import Chem
    allene = Chem.MolFromSmiles("CC=C=C")       # cumulene
    peroxide = Chem.MolFromSmiles("CCOOCC")     # peroxide
    benzene = Chem.MolFromSmiles("c1ccccc1")    # clean
    assert "allene_or_cumulene" in exotic_hits(allene)
    assert "peroxide" in exotic_hits(peroxide)
    assert has_exotic(allene) and has_exotic(peroxide)
    assert not has_exotic(benzene)
    assert exotic_hits(None) == []


def test_constrained_sampler_never_increases_exotic_rate():
    # Build a tiny trained generator, compare unconstrained vs constrained exotic rate.
    from esp_dti.dti_gen.bonds import bond_matrix_from_mol, decode_with_bonds
    from esp_dti.dti_gen.graph_gen import GraphGenConfig, GraphGenerator
    from esp_dti.dti_gen.represent import GenExample

    def _synth(smiles, mp=16, seed=0):
        from rdkit import Chem
        from rdkit.Chem import AllChem
        m = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(m, randomSeed=seed)
        AllChem.MMFFOptimizeMolecule(m)
        m = Chem.RemoveHs(m)
        coords, types, bm = bond_matrix_from_mol(m)
        r = np.random.default_rng(seed)
        pc = coords.mean(0) + r.normal(0, 5, (mp, 3))
        return GenExample(f"P{seed}", types, coords, r.integers(1, 5, mp), pc,
                          np.zeros(3), smiles=Chem.MolToSmiles(m), bond_types=bm)

    smiles = ["c1ccccc1", "CCO", "CC(=O)Nc1ccc(O)cc1", "c1ccncc1", "CC(C)Cc1ccccc1"]
    train = [_synth(s, seed=i) for i, s in enumerate(smiles)]
    gg = GraphGenerator(GraphGenConfig(epochs=15, d_model=32, device="cpu", seed=0))
    gg.train(train)

    def is_exotic(type_idx, bm):
        if len(type_idx) == 0:
            return False
        mol, flags = decode_with_bonds(type_idx, np.zeros((len(type_idx), 3)), bm,
                                       sanitize=True, valence_aware=False,
                                       largest_fragment=True)
        if mol is None or any(f.startswith("sanitize_failed") or f == "no_valid_atoms"
                              for f in flags):
            return False
        return has_exotic(mol)

    base = sum(is_exotic(*gg.sample(train[0], seed=s)) for s in range(12))
    cons = sum(is_exotic(*gg.sample_constrained(train[0], seed=s, max_tries=8))
               for s in range(12))
    assert cons <= base  # the constraint can only reduce (or equal) the exotic count
