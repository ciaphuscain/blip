"""Independent, transparent candidate ranking (M7).

Combines the evaluator's signals into a single ordering **without hiding
anything**: invalid candidates are kept and ranked last with their reason; every
raw sub-score is reported next to the composite so a user can disagree and
re-rank. The composite weights are an explicit, documented default heuristic —
*not* a learned or validated optimum — and docking enters the composite only when
its proxy passed validation (otherwise its weight is removed and the omission is
recorded on every candidate).

Signals (all higher-is-better after normalization):
  * qed        — RDKit QED, already in [0, 1].
  * sa         — synthetic accessibility mapped (10 − SA)/9 → [0, 1] (easier↑).
  * rules      — mean of {Ro5, Veber, Ghose, lead-like} booleans, in [0, 1],
                 with a PAINS penalty of 0.25 per alert (capped at the term).
  * docking    — validated pose-score proxy, min–max normalized across the set.

Nothing here is an affinity or a claim of efficacy; this orders *hypotheses*.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from esp_dti.dti_eval import admet as admet_mod
from esp_dti.dti_eval import chem as chem_mod
from esp_dti.dti_eval import sa as sa_mod

DEFAULT_WEIGHTS = {"qed": 0.30, "sa": 0.20, "rules": 0.20, "docking": 0.30}


@dataclass
class Candidate:
    cid: str
    smiles: str | None = None
    pose_coords: np.ndarray | None = None   # (N,3) for docking (optional)
    pose_elements: list[str] | None = None
    mol: object | None = None               # optional prebuilt RDKit mol


@dataclass
class Evaluation:
    cid: str
    valid: bool
    chem: dict
    admet: dict | None = None
    sa_score: float | None = None
    docking_score: float | None = None
    docking_note: str | None = None
    subscores: dict = field(default_factory=dict)
    composite: float | None = None
    rank: int | None = None
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        return d


def _rules_score(chem_report, admet_report) -> float:
    flags = [chem_report.passes_ro5, chem_report.passes_veber,
             admet_report.passes_ghose, admet_report.is_lead_like]
    base = float(np.mean([1.0 if f else 0.0 for f in flags]))
    pains_pen = 0.25 * min(len(chem_report.pains_alerts or []), 4)
    return max(0.0, base - pains_pen)


def evaluate_one(cand: Candidate, *, pocket=None, proxy=None) -> Evaluation:
    """Evaluate a single candidate (chemistry + ADMET + SA + optional docking)."""
    from rdkit import Chem

    src = cand.mol if cand.mol is not None else cand.smiles
    chem_report = chem_mod.analyze(src)
    if not chem_report.valid:
        return Evaluation(cid=cand.cid, valid=False, chem=chem_report.to_dict(),
                          flags=[f"invalid:{chem_report.error}"])

    mol = cand.mol if cand.mol is not None else Chem.MolFromSmiles(chem_report.smiles)
    admet_report = admet_mod.analyze(mol)
    sa_score = sa_mod.synthetic_accessibility(mol)

    docking_score, docking_note = None, None
    if cand.pose_coords is not None and cand.pose_elements is not None and pocket is not None:
        if proxy is not None and getattr(proxy, "validated", False):
            docking_score = proxy.score(cand.pose_coords, cand.pose_elements, pocket)
        else:
            docking_note = ("docking_proxy_unvalidated_excluded" if proxy is not None
                            else "no_docking_proxy")
    else:
        docking_note = "no_pose_for_docking"

    flags = []
    if chem_report.pains_alerts:
        flags.append(f"pains:{len(chem_report.pains_alerts)}")
    if not chem_report.passes_ro5:
        flags.append("ro5_fail")

    return Evaluation(
        cid=cand.cid, valid=True, chem=chem_report.to_dict(),
        admet=admet_report.to_dict(), sa_score=sa_score,
        docking_score=docking_score, docking_note=docking_note,
        subscores={"rules": round(_rules_score(chem_report, admet_report), 4),
                   "qed": chem_report.qed,
                   "sa_norm": (round((10.0 - sa_score) / 9.0, 4)
                               if sa_score is not None else None)},
        flags=flags)


def compose_and_rank(evals, *, proxy=None, weights=None) -> list[Evaluation]:
    """Compute composites over the signals each candidate actually has, then rank.

    Fairness: a candidate without a docking pose is scored on its remaining
    signals with the weights renormalized — it is NOT treated as "docks worst".
    Docking enters at all only if `proxy.validated`. Docking is min–max normalized
    across the valid candidates that carry a score. Composites of candidates with
    different available signals are therefore not strictly comparable; this is
    noted per candidate via `subscores.weights_used`. Invalid candidates are kept
    and placed last. Mutates and returns the evaluations."""
    weights = dict(weights or DEFAULT_WEIGHTS)
    valid = [e for e in evals if e.valid]

    use_docking = (proxy is not None and getattr(proxy, "validated", False)
                   and any(e.docking_score is not None for e in valid))
    if not use_docking:
        weights.pop("docking", None)

    dvals = [e.docking_score for e in valid if e.docking_score is not None]
    dlo, dhi = (min(dvals), max(dvals)) if dvals else (0.0, 1.0)
    dspan = (dhi - dlo) or 1.0

    for e in valid:
        parts = {"qed": e.subscores.get("qed"),
                 "sa": e.subscores.get("sa_norm"),
                 "rules": e.subscores.get("rules")}
        if use_docking and e.docking_score is not None:
            parts["docking"] = (e.docking_score - dlo) / dspan
        # keep only signals this candidate actually has, renormalize their weights
        avail = {k: weights[k] for k in weights
                 if k in parts and parts[k] is not None}
        wsum = sum(avail.values()) or 1.0
        avail = {k: v / wsum for k, v in avail.items()}
        e.composite = round(sum(avail[k] * float(parts[k]) for k in avail), 4)
        e.subscores["normalized"] = {k: round(float(parts[k]), 4) for k in avail}
        e.subscores["weights_used"] = {k: round(v, 4) for k, v in avail.items()}
        if not use_docking and proxy is not None:
            e.flags.append("docking_excluded_unvalidated")
        elif "docking" not in avail and proxy is not None and getattr(proxy, "validated", False):
            e.flags.append("no_docking_term")

    valid.sort(key=lambda e: e.composite, reverse=True)
    ordered = valid + [e for e in evals if not e.valid]
    for i, e in enumerate(ordered, 1):
        e.rank = i
    return ordered


def rank_candidates(cands, *, pocket=None, proxy=None, weights=None) -> list[Evaluation]:
    """Evaluate every candidate against one pocket, then compose + rank."""
    evals = [evaluate_one(c, pocket=pocket, proxy=proxy) for c in cands]
    return compose_and_rank(evals, proxy=proxy, weights=weights)
