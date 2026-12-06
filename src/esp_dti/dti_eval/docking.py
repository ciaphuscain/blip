"""Docking protocol: engine interface + validated geometric pose-scoring proxy (M7).

**What this is and is not.** A real docking program (AutoDock Vina, smina, gnina)
performs a conformational *search* with a trained/empirical scoring function and
returns an estimated binding affinity. No such engine is installed in this
environment. Rather than fabricate affinities, this module provides:

  1. `ExternalDockingEngine` — a thin interface that shells out to a real engine
     (vina/smina) *if one is on PATH*. Here it reports unavailable; the code path
     exists so a real engine drops in without touching callers.
  2. `PoseScoreProxy` — a transparent, dependency-free geometric complementarity
     score for a *given* pose: it rewards ligand–pocket atom pairs near van der
     Waals contact and penalizes clashes. It does **no** conformational search and
     predicts **no** affinity; it is a shape-/contact-complementarity proxy only.

**Validation before use (the M7 exit criterion).** The proxy is only allowed to
influence ranking after it passes an explicit, reproducible validation: for each
reference complex, the native co-crystal pose must score better than randomly
displaced decoy poses (native-pose recognition). `validate_proxy` runs this and
returns a pass/fail with the numbers; `PoseScoreProxy.validated` reflects it.
If validation fails, the ranker excludes docking and says so.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field

import numpy as np

# van der Waals radii (Å, Bondi 1964) for the elements we encounter.
VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "F": 1.47, "P": 1.80,
             "CL": 1.75, "BR": 1.85, "I": 1.98, "H": 1.20, "B": 1.92}
_DEFAULT_VDW = 1.70


@dataclass
class PocketSpec:
    """A pocket as plain geometry — no coupling to the generator."""
    coords: np.ndarray            # (M,3)
    elements: list[str]           # length M, element symbols (upper-cased on use)

    @property
    def center(self) -> np.ndarray:
        return self.coords.mean(axis=0) if len(self.coords) else np.zeros(3)


def _vdw(elem: str) -> float:
    return VDW_RADII.get(elem.upper(), _DEFAULT_VDW)


def score_pose(lig_coords, lig_elements, pocket: PocketSpec, *,
               cutoff: float = 8.0, d_min: float = 0.5, repulsion_cap: float = 5.0) -> float:
    """Geometric complementarity of a ligand pose in a pocket (higher = better).

    A truncated 12-6 Lennard-Jones contact potential over ligand–pocket atom
    pairs. For a pair at distance d with vdw-sum σ (= r0, the potential minimum):
        e = clip( (σ/d)¹² − 2·(σ/d)⁶ ,  −1,  repulsion_cap )
    so a pair sitting at van der Waals contact contributes −1 (favorable), pairs
    beyond σ contribute a small attractive tail, and overlapping pairs contribute
    a bounded clash penalty (the cap keeps a single bad contact from dominating,
    and makes scores interpretable). Only pairs within `cutoff` count; d is
    floored at `d_min` for numerical safety. The pose score is −Σe / n_lig, so
    **higher is better** and it is normalized by ligand size.

    This is a shape/contact-complementarity proxy for a *given* pose — not an
    affinity and not a search. Its discriminative power is established by
    `validate_proxy` (native-pose recognition) before any ranking uses it."""
    lig_coords = np.asarray(lig_coords, dtype=float)
    pk = np.asarray(pocket.coords, dtype=float)
    if len(lig_coords) == 0 or len(pk) == 0:
        return 0.0
    lig_r = np.array([_vdw(e) for e in lig_elements])
    pk_r = np.array([_vdw(e) for e in pocket.elements])

    d = np.sqrt(((lig_coords[:, None, :] - pk[None, :, :]) ** 2).sum(-1))  # (L,M)
    r0 = lig_r[:, None] + pk_r[None, :]
    ratio = r0 / np.clip(d, d_min, None)
    e = np.clip(ratio ** 12 - 2.0 * ratio ** 6, -1.0, repulsion_cap)
    e = np.where(d < cutoff, e, 0.0)
    return float(-e.sum() / max(len(lig_coords), 1))


def make_decoy_poses(lig_coords, n_decoys: int, *, seed: int = 0,
                     max_translation: float = 6.0, min_translation: float = 2.0):
    """Rigid decoy poses: random rotation about the ligand centroid + a random
    translation of magnitude in [min_translation, max_translation] Å. These are
    plausible *wrong* placements used to test whether the score prefers the
    native pose."""
    rng = np.random.default_rng(seed)
    lig = np.asarray(lig_coords, dtype=float)
    c = lig.mean(axis=0)
    out = []
    for _ in range(n_decoys):
        a = rng.normal(size=(3, 3))
        q, _r = np.linalg.qr(a)
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        mag = rng.uniform(min_translation, max_translation)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction) + 1e-9
        out.append((lig - c) @ q.T + c + mag * direction)
    return out


@dataclass
class PoseScoreProxy:
    """Validatable wrapper around `score_pose`."""
    validated: bool = False
    validation: dict = field(default_factory=dict)

    def score(self, lig_coords, lig_elements, pocket: PocketSpec) -> float:
        return score_pose(lig_coords, lig_elements, pocket)


def validate_proxy(complexes, *, n_decoys: int = 20, seed: int = 0,
                   min_frac_decoys_below: float = 0.75,
                   min_native_best_rate: float = 0.66) -> dict:
    """Native-pose recognition test.

    complexes: list of dicts {pdb_id, lig_coords, lig_elements, pocket}. For each,
    score the native pose and `n_decoys` randomly displaced decoys; a useful proxy
    scores the native above the decoys. Returns per-complex and aggregate numbers
    plus a `passed` verdict against the two thresholds."""
    per = []
    for cx in complexes:
        native = score_pose(cx["lig_coords"], cx["lig_elements"], cx["pocket"])
        decoys = [score_pose(dp, cx["lig_elements"], cx["pocket"])
                  for dp in make_decoy_poses(cx["lig_coords"], n_decoys, seed=seed)]
        decoys = np.asarray(decoys)
        frac_below = float((decoys < native).mean()) if len(decoys) else 0.0
        native_best = bool(native > decoys.max()) if len(decoys) else True
        per.append({"pdb_id": cx.get("pdb_id", "?"),
                    "native_score": round(native, 4),
                    "mean_decoy_score": round(float(decoys.mean()), 4),
                    "max_decoy_score": round(float(decoys.max()), 4),
                    "frac_decoys_below_native": round(frac_below, 3),
                    "native_is_best": native_best})
    frac = float(np.mean([p["frac_decoys_below_native"] for p in per])) if per else 0.0
    best_rate = float(np.mean([p["native_is_best"] for p in per])) if per else 0.0
    passed = bool(frac >= min_frac_decoys_below and best_rate >= min_native_best_rate)
    return {
        "passed": passed,
        "mean_frac_decoys_below_native": round(frac, 3),
        "native_best_rate": round(best_rate, 3),
        "n_complexes": len(per), "n_decoys": n_decoys,
        "thresholds": {"min_frac_decoys_below": min_frac_decoys_below,
                       "min_native_best_rate": min_native_best_rate},
        "per_complex": per,
    }


def build_validated_proxy(complexes, **kwargs) -> PoseScoreProxy:
    v = validate_proxy(complexes, **kwargs)
    return PoseScoreProxy(validated=v["passed"], validation=v)


class ExternalDockingEngine:
    """Adapter for a real docking engine (vina/smina) if one is installed.

    Present so a real engine drops in without changing callers. In this
    environment no engine is on PATH, so `available()` is False and `score`
    raises; the evaluator then falls back to the validated proxy and records that
    real docking was unavailable."""

    KNOWN = ("smina", "vina", "qvina2", "gnina")

    def __init__(self):
        self.binary = next((b for b in self.KNOWN if shutil.which(b)), None)

    def available(self) -> bool:
        return self.binary is not None

    def score(self, *args, **kwargs):  # pragma: no cover - no engine here
        if not self.available():
            raise RuntimeError("no docking engine on PATH (install vina/smina)")
        raise NotImplementedError(
            "real-engine invocation is a deployment concern; wire up "
            f"{self.binary} here when running with a docking engine")
