"""Generation baselines + evaluation splits for evidence experiments (M9).

A trained generator only earns its keep if it beats a trivial baseline on the
same metrics. `RandomCloudGenerator` is that null model: it places random atom
types at random positions on the ligand's spatial scale inside the pocket. It
honors the `SupportsSample` contract, so it drops straight into the M8 pipeline
and the M7 evaluator with no special-casing.

`leave_one_out` yields train/held-out partitions for a generalization probe —
at the current tiny data scale this measures overfitting, reported as such.
"""

from __future__ import annotations

import numpy as np

from esp_dti.dti_gen.represent import N_LIGAND_TYPES


class RandomCloudGenerator:
    """Null baseline: random atom types at random positions on the native
    ligand's spatial scale, centered in the pocket frame (origin)."""

    def __init__(self, scale: float | None = None):
        self.scale = scale  # if None, use each example's own ligand coord std

    def sample(self, example, n_atoms: int | None = None, *,
               use_size_prior: bool = False, seed=None):
        rng = np.random.default_rng(seed)
        n = n_atoms or example.n_ligand
        scale = self.scale
        if scale is None:
            lc = np.asarray(example.ligand_coords, dtype=float)
            scale = float(lc.std()) if len(lc) > 1 else 3.0
        coords = rng.normal(0.0, max(scale, 1e-3), size=(n, 3))
        types = rng.integers(1, N_LIGAND_TYPES, size=n)  # 1..T-1, never UNK
        return coords, types


def leave_one_out(examples):
    """Yield (index, train_examples, held_out_example) for each example."""
    for i in range(len(examples)):
        train = [e for j, e in enumerate(examples) if j != i]
        yield i, train, examples[i]
