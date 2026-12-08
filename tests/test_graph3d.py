"""C1 / BG6 tests: learned graph-conditioned 3D placement.

The guarantees that must hold regardless of training: the coordinate output is
E(3)-equivariant (rotation-equivariant, translation-invariant displacement); the
bond graph genuinely conditions the geometry (changing bonds changes the output, so
the model is not ignoring the graph); placement is reproducible; checkpoints restore
behaviour. Self-contained: synthetic ligands from SMILES."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from esp_dti.dti_gen.bonds import N_BOND_TYPES, bond_matrix_from_mol
from esp_dti.dti_gen.graph3d import (
    Graph3DConfig,
    Graph3DPlacer,
    GraphCond3DDenoiser,
)
from esp_dti.dti_gen.represent import N_LIGAND_TYPES, GenExample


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


_SMILES = ["c1ccccc1", "CCO", "CC(=O)Nc1ccc(O)cc1", "c1ccncc1", "CC(C)Cc1ccccc1"]


def _inputs(n=6, mp=10, seed=0):
    """Random denoiser inputs (1, n, ...) on CPU."""
    g = torch.Generator().manual_seed(seed)
    z_x = torch.randn(1, n, 3, generator=g)
    oh = torch.zeros(1, n, N_LIGAND_TYPES)
    idx = torch.randint(1, N_LIGAND_TYPES, (n,), generator=g)
    oh[0, torch.arange(n), idx] = 1.0
    bond = torch.zeros(1, n, n, dtype=torch.long)
    # a simple chain of single bonds
    for i in range(n - 1):
        bond[0, i, i + 1] = bond[0, i + 1, i] = 1
    lig_mask = torch.ones(1, n, dtype=torch.bool)
    pt = torch.randint(0, 5, (1, mp))
    pc = torch.randn(1, mp, 3, generator=g)
    pmask = torch.ones(1, mp, dtype=torch.bool)
    t = torch.tensor([0.5])
    return z_x, oh, bond, lig_mask, pt, pc, pmask, t


def test_coordinate_output_is_e3_equivariant():
    torch.manual_seed(0)
    den = GraphCond3DDenoiser(feat_dim=16, hidden_dim=16, n_layers=3, edge_dim=8)
    den.eval()
    z_x, oh, bond, lig_mask, pt, pc, pmask, t = _inputs()
    with torch.no_grad():
        eps = den(z_x, oh, bond, lig_mask, pt, pc, pmask, t)
        # random rotation (det +1) + translation applied to ALL coordinates
        a = torch.tensor(0.7)
        R = torch.tensor([[torch.cos(a), -torch.sin(a), 0.0],
                          [torch.sin(a), torch.cos(a), 0.0],
                          [0.0, 0.0, 1.0]])
        tr = torch.tensor([1.3, -2.1, 0.4])
        z_x2 = z_x @ R.T + tr
        pc2 = pc @ R.T + tr
        eps2 = den(z_x2, oh, bond, lig_mask, pt, pc2, pmask, t)
    # displacement is rotation-equivariant, translation-invariant
    assert torch.allclose(eps2, eps @ R.T, atol=1e-4), (eps2 - eps @ R.T).abs().max()


def test_bond_graph_conditions_the_geometry():
    """Changing the bond matrix must change the predicted displacement — otherwise
    the model is ignoring the graph (the failure the whole module exists to avoid)."""
    torch.manual_seed(0)
    den = GraphCond3DDenoiser(feat_dim=16, hidden_dim=16, n_layers=3, edge_dim=8)
    den.eval()
    z_x, oh, bond, lig_mask, pt, pc, pmask, t = _inputs()
    bond2 = bond.clone()
    bond2[0, 0, 1] = bond2[0, 1, 0] = 3  # single -> triple on one edge
    with torch.no_grad():
        eps = den(z_x, oh, bond, lig_mask, pt, pc, pmask, t)
        eps2 = den(z_x, oh, bond2, lig_mask, pt, pc, pmask, t)
    assert not torch.allclose(eps, eps2)


def test_place_shape_and_reproducible():
    train = [_synth(s, seed=i) for i, s in enumerate(_SMILES)]
    p = Graph3DPlacer(Graph3DConfig(epochs=3, timesteps=50, feat_dim=16,
                                    hidden_dim=16, device="cpu", seed=0))
    p.train(train)
    ex = train[0]
    a = p.place(ex, ex.ligand_types, ex.bond_types, seed=7)
    b = p.place(ex, ex.ligand_types, ex.bond_types, seed=7)
    assert a.shape == (ex.n_ligand, 3)
    assert np.allclose(a, b)


def test_checkpoint_roundtrip(tmp_path):
    train = [_synth(s, seed=i) for i, s in enumerate(_SMILES)]
    p = Graph3DPlacer(Graph3DConfig(epochs=3, timesteps=50, feat_dim=16,
                                    hidden_dim=16, device="cpu", seed=0))
    p.train(train)
    path = tmp_path / "placer.pt"
    p.save(path)
    ex = train[1]
    before = p.place(ex, ex.ligand_types, ex.bond_types, seed=3)
    p2 = Graph3DPlacer.load(path)
    after = p2.place(ex, ex.ligand_types, ex.bond_types, seed=3)
    assert np.allclose(before, after)


def test_device_cpu():
    p = Graph3DPlacer(Graph3DConfig(epochs=1, timesteps=10, device="cpu"))
    assert p.device == "cpu"
    assert N_BOND_TYPES == 5  # guards the bond-embedding size assumption
