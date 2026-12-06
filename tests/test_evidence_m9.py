"""M9 evidence-helper tests: the random-cloud null baseline, leave-one-out
partitioning, and that the baseline plugs into the M8 pipeline unchanged."""

import numpy as np
import pytest

pytest.importorskip("rdkit")

from esp_dti.dti_eval.docking import PoseScoreProxy
from esp_dti.dti_gen.baselines import RandomCloudGenerator, leave_one_out
from esp_dti.dti_gen.represent import N_LIGAND_TYPES, GenExample
from esp_dti.pipeline import run_generate_evaluate


def _example(pid, nl=6, mp=30, seed=0, smiles="c1ccccc1"):
    r = np.random.default_rng(seed)
    return GenExample(pid, r.integers(1, 5, nl), r.normal(0, 1.5, (nl, 3)),
                      r.integers(1, 5, mp), r.normal(0, 6, (mp, 3)), np.zeros(3),
                      smiles=smiles)


def test_random_cloud_shapes_types_and_determinism():
    ex = _example("A", nl=8)
    gen = RandomCloudGenerator()
    c1, t1 = gen.sample(ex, seed=3)
    c2, t2 = gen.sample(ex, seed=3)
    assert c1.shape == (8, 3) and t1.shape == (8,)
    assert np.array_equal(c1, c2) and np.array_equal(t1, t2)   # seeded determinism
    assert t1.min() >= 1 and t1.max() <= N_LIGAND_TYPES - 1     # never UNK (0)


def test_random_cloud_respects_n_atoms():
    ex = _example("A", nl=8)
    c, t = RandomCloudGenerator().sample(ex, n_atoms=5, seed=0)
    assert c.shape == (5, 3) and t.shape == (5,)


def test_leave_one_out_partitions():
    exs = [_example(p, seed=i) for i, p in enumerate("ABCD")]
    parts = list(leave_one_out(exs))
    assert len(parts) == 4
    for i, train, held in parts:
        assert held is exs[i]
        assert len(train) == 3 and held not in train


def test_random_cloud_plugs_into_pipeline():
    exs = [_example("A", seed=1), _example("B", seed=2)]
    reports = run_generate_evaluate(RandomCloudGenerator(), exs, n_candidates=2,
                                    seed=0, docking_proxy=PoseScoreProxy(validated=False))
    assert len(reports) == 2
    for rep in reports:
        gen_recs = [c for c in rep.candidates if c.source == "generated"]
        assert len(gen_recs) == 2
        assert all(c.rank is not None for c in rep.candidates)
