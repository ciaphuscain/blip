"""Measurable "useful molecule" criteria and a reranking baseline (plan Part B, steps 1-2).

"Useful" here is deliberately narrow and measurable: a candidate must be valid and a single
connected molecule, pass drug-likeness and synthesizability thresholds, avoid PAINS
alerts, and satisfy Lipinski's rule-of-five. Every number comes from the independent
`dti_eval` evaluator, which shares no weights or data with the generator. Nothing here
measures binding affinity, and a passing candidate is a hypothesis, not a drug.

The reranking baseline samples a pool from the generator for one pocket, scores each
connected candidate, and orders the pool by the composite and by Pareto front. It is SELECTION
from the generator's own output, not learned generation: reporting "top-k passes more
often than the pool" describes the ranking, not an improvement in the generator. Both
rates are reported so the difference is visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

import numpy as np

from esp_dti.dti_eval import chem as chemeval
from esp_dti.dti_eval import sa as saeval
from esp_dti.dti_eval.pareto import pareto_rank
from esp_dti.dti_eval.rank import Candidate, compose_and_rank, evaluate_one
from esp_dti.dti_gen.benchmark import _decode, _largest_fragment


@dataclass(frozen=True)
class Criteria:
    """Thresholds for a "useful" candidate. Defaults are conventional drug-likeness cut-offs,
    stated here so they can be changed and reported rather than hidden."""

    min_qed: float = 0.5          # Bickerton QED; higher = more drug-like
    max_sa: float = 4.0           # Ertl SA; lower = easier to synthesize
    allow_pains: bool = False     # PAINS alerts flag frequent-hitter chemotypes
    require_ro5: bool = True      # Lipinski rule-of-five
    require_connected: bool = True

    def check(self, row: dict) -> bool:
        """Fail-closed: a candidate whose score is missing cannot pass that criterion."""
        if not row.get("valid"):
            return False
        if self.require_connected and not row.get("connected"):
            return False
        qed = row.get("qed")
        if qed is None or qed < self.min_qed:
            return False
        sa = row.get("sa")
        if self.max_sa is not None and (sa is None or sa > self.max_sa):
            return False
        if not self.allow_pains and row.get("pains"):
            return False
        return not (self.require_ro5 and not row.get("ro5"))


def _row_from_mol(mol, *, connected: bool) -> dict:
    rep = chemeval.analyze(mol)
    sa = saeval.synthetic_accessibility(mol) if saeval.available() else None
    return {
        "valid": bool(rep.valid),
        "connected": bool(connected),
        "qed": rep.qed,
        "sa": sa,
        "pains": bool(rep.pains_alerts),
        "ro5": rep.passes_ro5,
    }


def score_pool(samples, criteria: Criteria | None = None) -> dict:
    """Score a pool of graph-first samples, given as (type_idx, bond_matrix) pairs.

    Decodes each sample without largest-fragment extraction, so a fragmented draw is counted
    as not connected rather than silently repaired. Returns pass rates and median scores over
    the whole pool (invalid draws count against the pass rate)."""
    criteria = criteria or Criteria()
    rows = []
    for type_idx, bm in samples:
        mol, nfrag, valid = _decode(type_idx, np.zeros((len(type_idx), 3)), bm,
                                    connectivity="matrix")
        if not valid:
            rows.append({"valid": False, "connected": False})
            continue
        rows.append(_row_from_mol(_largest_fragment(mol), connected=(nfrag == 1)))
    n = len(rows)
    passing = [r for r in rows if criteria.check(r)]
    qeds = [r["qed"] for r in rows if r.get("qed") is not None]
    sas = [r["sa"] for r in rows if r.get("sa") is not None]
    return {
        "n": n,
        "pass_rate": round(len(passing) / max(n, 1), 4),
        "valid_connected_rate": round(sum(1 for r in rows if r.get("valid")
                                          and r.get("connected")) / max(n, 1), 4),
        "qed_median": round(median(qeds), 3) if qeds else None,
        "sa_median": round(median(sas), 2) if sas else None,
        "sa_unavailable": sum(1 for r in rows if r.get("valid") and r.get("sa") is None),
    }


def rerank_for_pocket(gg, example, *, n: int = 32, seed: int = 0, k: int = 5,
                      criteria: Criteria | None = None) -> dict:
    """Sample ``n`` candidates for one pocket, rank the valid connected ones, and compare the
    top-``k`` against the whole pool on the criteria. Ordering is Pareto front first, then
    composite within a front (``pareto_rank``), so the top-k is the non-dominated set first,
    not simply the highest composite. Selection only; see the module doc."""
    criteria = criteria or Criteria()
    samples = [gg.sample(example, seed=seed + i) for i in range(n)]
    pool = score_pool(samples, criteria)

    cands, rows = [], []
    for i, (type_idx, bm) in enumerate(samples):
        mol, nfrag, valid = _decode(type_idx, np.zeros((len(type_idx), 3)), bm,
                                    connectivity="matrix")
        if not valid or nfrag != 1:
            continue
        cands.append(Candidate(cid=f"s{i}", mol=mol))
    evals = [evaluate_one(c) for c in cands]
    ranked = pareto_rank(compose_and_rank(evals))
    ranked = [e for e in ranked if e.valid]

    top = ranked[:k]
    for e in top:
        rows.append({
            "cid": e.cid,
            "composite": e.composite,
            "pareto_front": e.subscores.get("pareto_front"),
            "valid": True,
            "connected": True,
            "qed": e.chem.get("qed"),
            "sa": e.sa_score,
            "pains": bool(e.chem.get("pains_alerts")),
            "ro5": e.chem.get("passes_ro5"),
        })
    topk_pass = sum(1 for r in rows if criteria.check(r))
    return {
        "pool": pool,
        "top_k": len(top),
        "top_k_pass_rate": round(topk_pass / max(len(top), 1), 4) if top else None,
        "top_k_rows": rows,
        "note": "selection from the generator's own pool; not learned generation",
    }
