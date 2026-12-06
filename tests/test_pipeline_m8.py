"""M8 integration tests: the generate→evaluate pipeline keeps and flags invalid
candidates (hides nothing), captures provenance, and emits reports."""

import numpy as np
import pytest

pytest.importorskip("rdkit")

from esp_dti.dti_eval.docking import PoseScoreProxy
from esp_dti.dti_gen.represent import GenExample
from esp_dti.pipeline import (
    Provenance,
    report_to_markdown,
    run_generate_evaluate,
)


def _example(pid, nl=6, mp=30, seed=0, smiles="c1ccccc1"):
    r = np.random.default_rng(seed)
    return GenExample(pid, r.integers(1, 5, nl), r.normal(0, 1.5, (nl, 3)),
                      r.integers(1, 5, mp), r.normal(0, 6, (mp, 3)), np.zeros(3),
                      smiles=smiles)


class _StubGen:
    """Returns a fixed (coords, types) sample so decode outcomes are controlled."""

    def __init__(self, coords, types):
        self._c, self._t = coords, types

    def sample(self, example, n_atoms=None, *, use_size_prior=False, seed=None):
        return self._c, self._t


def test_provenance_capture_populated():
    p = Provenance.capture(seed=7, generator={"method": "flow"}, decoder="d")
    assert p.seed == 7 and p.decoder == "d"
    assert set(p.versions) == {"numpy", "torch", "rdkit"}
    assert isinstance(p.created_utc, str) and p.created_utc


def test_pipeline_keeps_invalid_generated_candidate():
    # all-UNK atom types -> decoder yields no valid atoms -> invalid candidate
    bad_coords = np.zeros((5, 3))
    bad_types = np.zeros(5, dtype=int)   # all index 0 == UNK
    gen = _StubGen(bad_coords, bad_types)
    exs = [_example("AAA", seed=1), _example("BBB", seed=2)]

    reports = run_generate_evaluate(gen, exs, n_candidates=3, seed=0,
                                    docking_proxy=PoseScoreProxy(validated=False))
    assert len(reports) == 2
    for rep in reports:
        assert rep.n_generated == 3
        gen_recs = [c for c in rep.candidates if c.source == "generated"]
        nat_recs = [c for c in rep.candidates if c.source == "native"]
        # every generated candidate is kept (not dropped) ...
        assert len(gen_recs) == 3
        # ... and each is flagged invalid rather than silently omitted
        assert all(not c.valid for c in gen_recs)
        assert all(c.error for c in gen_recs)
        # native (valid benzene) is present and ranks above the invalid ones
        assert len(nat_recs) == 1 and nat_recs[0].valid
        assert nat_recs[0].rank < min(c.rank for c in gen_recs)
        # provenance recorded
        assert rep.provenance["decoder"] == "decode_to_mol_valence"


def test_pipeline_valid_generated_candidate_is_ranked():
    # a spread-out carbon cloud decodes to a sanitizable connectivity graph
    r = np.random.default_rng(0)
    coords = r.normal(0, 2.0, (7, 3))
    types = np.array([1, 1, 1, 2, 3, 1, 4])  # C/N/O mix, no UNK
    gen = _StubGen(coords, types)
    exs = [_example("CCC", seed=3)]
    reports = run_generate_evaluate(gen, exs, n_candidates=2, seed=0,
                                    docking_proxy=PoseScoreProxy(validated=False))
    rep = reports[0]
    gen_recs = [c for c in rep.candidates if c.source == "generated"]
    assert len(gen_recs) == 2
    assert any(c.valid for c in gen_recs)
    assert all(c.rank is not None for c in rep.candidates)


def test_report_to_markdown_renders_table():
    gen = _StubGen(np.zeros((4, 3)), np.zeros(4, dtype=int))
    reports = run_generate_evaluate(gen, [_example("ZZZ")], n_candidates=1, seed=0,
                                    docking_proxy=PoseScoreProxy(validated=False))
    md = report_to_markdown(reports[0])
    assert "## Pocket ZZZ" in md
    assert "| rank | candidate |" in md
