"""C5 / BG12 integration tests + BG9 Pareto.

Prove the two things integration must not get wrong: (1) the DEFAULT path stays exactly
the proven pocket-only generator (BlipGenerator with multimodal=False == GraphGenerator,
bit-for-bit), and (2) the multimodal conditioning is NON-INERT and does not break
equivariance (a nonzero conditioning changes the element logits that drive generation;
the conditioner is E(3)-invariant in the pocket coordinates). Plus BG9 Pareto-front
correctness on hand-built evaluations."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from esp_dti.dti_gen.graph_gen import GraphGenConfig, GraphGenerator


class _Ex:
    """Minimal GenExample-like fixture: a small pocket, no ligand needed for sampling."""
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        m = 8
        self.pocket_types = rng.integers(0, 5, size=m).astype(np.int64)
        self.pocket_coords = rng.normal(size=(m, 3)).astype(np.float32)


def _gg():
    gg = GraphGenerator(GraphGenConfig(d_model=32, n_gnn_layers=2, epochs=0, max_atoms=12))
    return gg


# ---- default path unchanged ----

def test_blipgen_default_path_is_bitwise_pocket_only():
    from esp_dti.dti_blipgen.generator import BlipGenerator
    gg = _gg()
    ex = _Ex(1)
    t_direct, b_direct = gg.sample(ex, seed=7)
    bg = BlipGenerator(gg)                       # no conditioner
    t_bg, b_bg = bg.sample(ex, seed=7, multimodal=False)
    assert np.array_equal(t_direct, t_bg)
    assert np.array_equal(b_direct, b_bg)


def test_extra_cond_none_equals_no_extra_cond():
    gg = _gg()
    ex = _Ex(2)
    a = gg.sample(ex, seed=3)
    b = gg.sample(ex, seed=3, extra_cond=None)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


# ---- multimodal is non-inert ----

def test_conditioning_reaches_element_logits():
    """A nonzero extra_cond must change the first-step element logits (the quantity that
    drives every generation decision) — otherwise the multimodal path would be inert."""
    gg = _gg()
    ex = _Ex(3)
    c = gg.model.pocket(torch.tensor(ex.pocket_types),
                        torch.tensor(ex.pocket_coords).float())
    _, g0 = gg.model.graph([], np.zeros((0, 0), dtype=np.int64))
    base = gg.model.elem_logits(g0, c)
    extra = torch.ones_like(c) * 3.0
    moved = gg.model.elem_logits(g0, c + extra)
    assert not torch.allclose(base, moved, atol=1e-4)


def test_conditioner_is_e3_invariant_and_nonzero():
    from esp_dti.dti_blipgen.generator import MultiModalConditioner
    torch.manual_seed(0)
    cond = MultiModalConditioner(d_model=32, d_cond=32, n_prot_layers=2,
                                 n_fusion_layers=2).eval()
    ex = _Ex(4)
    v1 = cond(ex)
    assert v1.shape == (32,)
    assert torch.isfinite(v1).all() and v1.abs().sum() > 0      # a real, nonzero vector

    ex2 = _Ex(4)
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    ex2.pocket_coords = (ex.pocket_coords @ R.T) + np.array([2.0, -1.0, 0.5], np.float32)
    v2 = cond(ex2)
    assert torch.allclose(v1, v2, atol=1e-4)                    # invariant to pocket pose


def test_blipgen_multimodal_requires_conditioner():
    from esp_dti.dti_blipgen.generator import BlipGenerator
    bg = BlipGenerator(_gg())
    with pytest.raises(ValueError):
        bg.sample(_Ex(5), seed=1, multimodal=True)


# ---- BG9 Pareto ----

def _mk_eval(cid, qed, sa, rules, valid=True):
    from esp_dti.dti_eval.rank import Evaluation
    e = Evaluation(cid=cid, valid=valid, chem={})
    e.subscores["normalized"] = {"qed": qed, "sa": sa, "rules": rules}
    return e


def test_pareto_front_excludes_dominated():
    from esp_dti.dti_eval.pareto import pareto_front
    a = _mk_eval("a", 0.9, 0.9, 0.9)      # dominates b and c
    b = _mk_eval("b", 0.5, 0.5, 0.5)      # dominated by a
    c = _mk_eval("c", 0.2, 0.95, 0.3)     # NOT dominated by a (better on sa)
    front = pareto_front([a, b, c])
    cids = {e.cid for e in front}
    assert "a" in cids and "c" in cids and "b" not in cids


def test_pareto_rank_assigns_fronts_and_sorts():
    from esp_dti.dti_eval.pareto import pareto_rank
    a = _mk_eval("a", 0.9, 0.9, 0.9)
    b = _mk_eval("b", 0.5, 0.5, 0.5)
    c = _mk_eval("c", 0.2, 0.95, 0.3)
    bad = _mk_eval("bad", 0.0, 0.0, 0.0, valid=False)
    ordered = pareto_rank([b, a, c, bad])
    assert a.subscores["pareto_front"] == 0
    assert c.subscores["pareto_front"] == 0        # non-dominated (trade-off)
    assert b.subscores["pareto_front"] == 1        # dominated by a
    assert bad.subscores["pareto_front"] is None
    assert ordered[-1].cid == "bad"                # invalid sorts last
