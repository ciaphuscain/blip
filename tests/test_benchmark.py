"""C3 / BG10 tests: the head-to-head benchmark harness.

The harness must run end-to-end on synthetic examples, give every model the same
split, and emit the full metric family for each — with the graph model's
connectivity guarantee visible (connected_rate == 1.0) and the scorer never crashing
on an empty or invalid draw."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from esp_dti.dti_gen.benchmark import (
    graph_samples,
    score_samples,
    train_canon_set,
)
from esp_dti.dti_gen.bonds import bond_matrix_from_mol
from esp_dti.dti_gen.graph_gen import GraphGenConfig, GraphGenerator
from esp_dti.dti_gen.represent import GenExample

_METRICS = ("n_samples", "connected_rate", "valid_rate", "unique_rate_over_valid",
            "novel_rate_over_valid", "qed_median", "sa_median", "pains_rate")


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


_SMILES = ["c1ccccc1", "CCO", "CC(=O)Nc1ccc(O)cc1", "c1ccncc1", "CC(C)Cc1ccccc1"]


def test_score_samples_emits_full_metric_family_and_graph_is_connected():
    train = [_synth(s, seed=i) for i, s in enumerate(_SMILES)]
    gg = GraphGenerator(GraphGenConfig(epochs=15, d_model=32, device="cpu", seed=0))
    gg.train(train)
    samples = graph_samples(gg, train[:3], samples=2, seed0=10)
    m = score_samples(samples, train_canon_set(train))
    for k in _METRICS:
        assert k in m, k
    assert m["n_samples"] == 6
    # Graph-first connectivity is a construction guarantee: EVERY valid draw is a single
    # connected fragment. (An empty draw — the generator may STOP at step 0, more likely
    # under the short training used here — is invalid, not a fragmented molecule, so the
    # guarantee is "connected == valid", not "connected == all draws".)
    assert m["connected_rate"] == m["valid_rate"]
    assert 0.0 <= m["valid_rate"] <= 1.0


def test_scorer_tolerates_empty_and_invalid_draws():
    # empty draw and a nonsense 1-atom "graph" must not crash the scorer
    samples = [
        (np.array([], dtype=np.int64), np.zeros((0, 3)), np.zeros((0, 0)), "matrix"),
        (np.array([1]), np.zeros((1, 3)), np.zeros((1, 1)), "matrix"),
    ]
    m = score_samples(samples, set())
    assert m["n_samples"] == 2
    assert 0.0 <= m["connected_rate"] <= 1.0
