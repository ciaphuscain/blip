"""BG9 — multi-objective / Pareto ranking over the independent evaluation panel.

A single weighted composite (``rank.compose_and_rank``) collapses several objectives
into one number, which hides trade-offs: a molecule that is best on QED but worst on SA
can out-rank a balanced one. Pareto (non-dominated) ranking keeps the trade-off explicit
— it returns the set of candidates that no other candidate beats on *every* objective at
once.

This module reuses the per-objective normalized scores that ``rank.compose_and_rank``
already computes (``Evaluation.subscores["normalized"]``, each in [0,1], higher = better),
so it adds the multi-objective view on top of the existing panel without recomputing
chemistry. It imports nothing from the generator: the evaluator stays independent.

Objectives are treated as "higher is better" because that is the convention
``compose_and_rank`` normalizes to (QED up, SA normalized so simpler is higher, rules up,
docking min-max normalized). No objective here is binding affinity; the docking term is
a validated-proxy score only and is absent unless ``proxy.validated``."""

from __future__ import annotations

from .rank import Evaluation


def _objective_vector(e: Evaluation) -> dict[str, float]:
    return dict(e.subscores.get("normalized", {}))


def _dominates(a: dict[str, float], b: dict[str, float]) -> bool:
    """True if a dominates b: a >= b on every shared objective and > on at least one.
    Only objectives present in BOTH are compared (candidates can carry different signals,
    e.g. one lacks a docking pose); with no shared objective, neither dominates."""
    shared = set(a) & set(b)
    if not shared:
        return False
    ge_all = all(a[k] >= b[k] for k in shared)
    gt_any = any(a[k] > b[k] for k in shared)
    return ge_all and gt_any


def pareto_front(evals: list[Evaluation]) -> list[Evaluation]:
    """The non-dominated set among the VALID evaluations (invalid ones excluded).
    Order follows the input."""
    valid = [e for e in evals if e.valid]
    vecs = {id(e): _objective_vector(e) for e in valid}
    front = []
    for e in valid:
        ve = vecs[id(e)]
        if not any(_dominates(vecs[id(o)], ve) for o in valid if o is not e):
            front.append(e)
    return front


def pareto_rank(evals: list[Evaluation]) -> list[Evaluation]:
    """Assign each VALID evaluation a Pareto front index in ``subscores['pareto_front']``
    (0 = non-dominated front, 1 = next, ...) by iterative non-dominated sorting, and
    return the evals sorted by that index (ties keep input order). Invalid evals get
    front index ``None`` and sort last. Mutates and returns the list."""
    valid = [e for e in evals if e.valid]
    invalid = [e for e in evals if not e.valid]
    vecs = {id(e): _objective_vector(e) for e in valid}

    remaining = list(valid)
    front_idx = 0
    ordered: list[Evaluation] = []
    while remaining:
        current = [e for e in remaining
                   if not any(_dominates(vecs[id(o)], vecs[id(e)])
                              for o in remaining if o is not e)]
        if not current:                      # safety: cycle-free by construction, but guard
            current = list(remaining)
        for e in current:
            e.subscores["pareto_front"] = front_idx
        ordered.extend(current)
        remaining = [e for e in remaining if e not in current]
        front_idx += 1

    for e in invalid:
        e.subscores["pareto_front"] = None
    return ordered + invalid
