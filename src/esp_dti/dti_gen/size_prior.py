"""Empirical ligand-size prior conditioned on pocket size (M6).

M5 took the number of ligand atoms as *given* (copied from the reference ligand)
— so it could never generate a molecule de novo without being told how big it is.
M6 adds a tiny, honest prior p(n_ligand | pocket) so sampling is self-contained.

The model is deliberately simple: a least-squares line n_ligand ≈ a·n_pocket + b
with a residual spread, plus the raw observed counts as an empirical fallback.
Larger pockets tend to bind larger ligands, so pocket size is a weak but real
predictor; with only a handful of training complexes this is an *illustrative*
prior, not a calibrated one, and the fit statistics are reported so the caller
can see how little is behind it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SizePrior:
    slope: float = 0.0
    intercept: float = 0.0
    resid_std: float = 1.0
    n_min: int = 1
    n_max: int = 1000
    observed: list[int] = field(default_factory=list)
    n_fit: int = 0

    @classmethod
    def fit(cls, examples) -> SizePrior:
        pn = np.array([e.n_pocket for e in examples], dtype=float)
        ln = np.array([e.n_ligand for e in examples], dtype=float)
        observed = [int(x) for x in ln]
        n_min, n_max = int(ln.min()), int(ln.max())
        # Need ≥2 distinct pocket sizes for a meaningful slope; else fall back to
        # a flat prior at the mean ligand size.
        if len(examples) >= 2 and np.ptp(pn) > 0:
            a, b = np.polyfit(pn, ln, 1)
            resid = ln - (a * pn + b)
            resid_std = float(np.sqrt(np.mean(resid ** 2)))
        else:
            a, b = 0.0, float(ln.mean()) if len(ln) else 0.0
            resid_std = float(ln.std()) if len(ln) > 1 else 0.0
        return cls(slope=float(a), intercept=float(b),
                   resid_std=max(resid_std, 1e-6), n_min=n_min, n_max=n_max,
                   observed=observed, n_fit=len(examples))

    def mean(self, n_pocket: int) -> float:
        return self.slope * float(n_pocket) + self.intercept

    def sample(self, n_pocket: int, rng: np.random.Generator | None = None) -> int:
        """Draw a plausible ligand atom count for a pocket of `n_pocket` atoms."""
        rng = rng or np.random.default_rng()
        n = self.mean(n_pocket) + rng.normal(0.0, self.resid_std)
        lo = max(1, self.n_min - 2)
        hi = self.n_max + 2
        return int(np.clip(round(n), lo, hi))

    def as_dict(self) -> dict:
        return {"slope": self.slope, "intercept": self.intercept,
                "resid_std": self.resid_std, "n_min": self.n_min,
                "n_max": self.n_max, "n_fit": self.n_fit,
                "observed_counts": self.observed}
