"""GPU smoke tests. Skipped automatically when no CUDA GPU is visible, so the default
CPU suite is unchanged. Run on a GPU machine with:

    python -I -m pytest tests/test_gpu.py -v

They check the properties that break first when code moves to CUDA: that every tensor
lives on one device, that training and sampling run, and that checkpoints round-trip.
They do NOT check scientific quality; that is what the evidence runs are for."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from esp_dti.common.device import cuda_available

pytestmark = pytest.mark.skipif(not cuda_available(), reason="no CUDA GPU visible")


def _synth(smiles="CCO", mp=12, seed=0):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from esp_dti.dti_gen.bonds import bond_matrix_from_mol
    from esp_dti.dti_gen.represent import GenExample

    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(m)
    m = Chem.RemoveHs(m)
    coords, types, bm = bond_matrix_from_mol(m)
    r = np.random.default_rng(seed)
    pc = coords.mean(0) + r.normal(0, 5, (mp, 3))
    return GenExample(f"P{seed}", types, coords, r.integers(1, 5, mp), pc,
                      np.zeros(3), smiles=Chem.MolToSmiles(m), bond_types=bm)


def test_resolve_device_selects_cuda():
    from esp_dti.common.device import resolve_device

    assert resolve_device("auto") == "cuda"
    assert resolve_device("cuda") == "cuda"


def test_graph_generator_trains_and_samples_on_cuda():
    from esp_dti.dti_gen.graph_gen import GraphGenConfig, GraphGenerator

    ex = [_synth("CCO", seed=0), _synth("c1ccccc1", seed=1)]
    gg = GraphGenerator(GraphGenConfig(epochs=2, d_model=32, device="cuda", seed=0))
    assert next(gg.model.parameters()).device.type == "cuda"
    hist = gg.train(ex)
    assert len(hist) == 2 and np.isfinite(hist[-1]["loss"])
    type_idx, bonds = gg.sample(ex[0], seed=3)
    assert len(type_idx) >= 1
    assert bonds.shape == (len(type_idx), len(type_idx))


def test_multimodal_conditioner_runs_on_cuda():
    from esp_dti.dti_blipgen.generator import MultiModalConditioner

    cond = MultiModalConditioner(d_model=32, d_cond=32).to("cuda")
    v = cond(_synth("CCO", seed=2))
    assert v.device.type == "cuda"
    assert torch.isfinite(v).all()


def test_checkpoint_round_trip_on_cuda(tmp_path):
    from esp_dti.dti_gen.graph_gen import GraphGenConfig, GraphGenerator

    gg = GraphGenerator(GraphGenConfig(epochs=0, d_model=32, device="cuda", seed=0))
    path = tmp_path / "ck.pt"
    gg.save(path)
    gg2 = GraphGenerator.load(path, device="cuda")
    assert next(gg2.model.parameters()).device.type == "cuda"
    a = gg.sample(_synth("CCO", seed=4), seed=5)
    b = gg2.sample(_synth("CCO", seed=4), seed=5)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
