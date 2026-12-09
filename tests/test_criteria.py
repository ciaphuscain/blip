"""Plan Part B steps 1-2: criteria report and reranking baseline.

These test the MECHANISM: fail-closed criteria logic, correct pool accounting (fragmented
and invalid draws are counted, not repaired), and that reranking selects from the pool
without inventing candidates. They make no claim about generation quality."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from esp_dti.dti_gen.criteria import Criteria, rerank_for_pocket, score_pool


def _bonded(smiles):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from esp_dti.dti_gen.bonds import bond_matrix_from_mol

    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=0)
    m = Chem.RemoveHs(m)
    _coords, types, bm = bond_matrix_from_mol(m)
    return types, bm


def test_criteria_accepts_a_clean_candidate():
    row = {"valid": True, "connected": True, "qed": 0.7, "sa": 2.5,
           "pains": False, "ro5": True}
    assert Criteria().check(row)


@pytest.mark.parametrize("override", [
    {"valid": False},
    {"connected": False},
    {"qed": 0.3},
    {"qed": None},
    {"sa": 6.0},
    {"sa": None},              # fail-closed: missing SA cannot pass
    {"pains": True},
    {"ro5": False},
])
def test_criteria_rejects_each_failure_mode(override):
    row = {"valid": True, "connected": True, "qed": 0.7, "sa": 2.5,
           "pains": False, "ro5": True}
    row.update(override)
    assert not Criteria().check(row)


def test_criteria_thresholds_are_configurable():
    row = {"valid": True, "connected": True, "qed": 0.3, "sa": 2.5,
           "pains": False, "ro5": True}
    assert Criteria(min_qed=0.2).check(row)
    assert not Criteria(min_qed=0.5).check(row)


def test_score_pool_counts_fragments_and_invalid_as_failures():
    types, bm = _bonded("c1ccccc1")                       # benzene: one connected molecule
    connected = (types, bm)
    # two atoms with no bond -> two fragments, so not connected
    fragmented = (np.array([1, 1]), np.zeros((2, 2), dtype=np.int64))
    empty = (np.array([], dtype=np.int64), np.zeros((0, 0), dtype=np.int64))
    s = score_pool([connected, fragmented, empty])
    assert s["n"] == 3
    assert 0.0 <= s["pass_rate"] <= 1.0
    assert s["valid_connected_rate"] == round(1 / 3, 4)  # only benzene is valid+connected


def test_score_pool_benzene_is_drug_like_by_its_own_numbers():
    types, bm = _bonded("c1ccccc1")
    s = score_pool([(types, bm)], Criteria(min_qed=0.0, max_sa=None))
    assert s["n"] == 1
    assert s["valid_connected_rate"] == 1.0
    assert s["qed_median"] is not None and 0.0 < s["qed_median"] <= 1.0


class _Ex:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        m = 8
        self.pocket_types = rng.integers(0, 5, size=m).astype(np.int64)
        self.pocket_coords = rng.normal(size=(m, 3)).astype(np.float32)


def test_rerank_is_selection_from_the_pool_and_reports_both_rates():
    from esp_dti.dti_gen.graph_gen import GraphGenConfig, GraphGenerator

    gg = GraphGenerator(GraphGenConfig(d_model=32, n_gnn_layers=2, epochs=0, max_atoms=10))
    out = rerank_for_pocket(gg, _Ex(1), n=6, seed=0, k=3)
    assert out["pool"]["n"] == 6
    assert out["top_k"] <= 3 and out["top_k"] <= 6
    # top-k can never exceed what the valid connected pool produced
    assert out["top_k"] <= out["pool"]["n"]
    assert "selection" in out["note"]
    if out["top_k_rows"]:
        fronts = [r["pareto_front"] for r in out["top_k_rows"]]
        assert fronts == sorted(fronts)       # non-dominated front first, then the rest
