"""BG4: Protein-Molecule Matching (PMM) head.

A binary matching head over the fused CLS vector: does this molecule plausibly go with
this pocket? Adapts the M3 hard-negative mining (the one M3 path whose gradient did
reach the classifier). Two guardrails the BG0 audit demands:

* **Never an affinity.** PMM is a compatibility classifier, not a binding-constant
  predictor. ``is_affinity`` is False and :meth:`as_affinity` raises, so the score is
  not mistaken for Kd/IC50 (master §5.2).
* **Leakage-safe negatives.** :meth:`make_negative_pairs` only pairs a protein with a
  molecule from a *different* complex, so a true partner is never used as a negative.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class PMMHead(nn.Module):
    is_affinity = False  # PMM is compatibility, NOT binding affinity

    def __init__(self, d_model: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, fused_pooled):
        """fused_pooled (B,d) -> match logit (B,)."""
        return self.net(fused_pooled).squeeze(-1)

    def match_probability(self, fused_pooled):
        """Calibrated-range match probability in [0,1] (a compatibility score)."""
        return torch.sigmoid(self.forward(fused_pooled))

    def loss(self, pos_pooled, neg_pooled):
        """BCE: positives (matched pairs) -> 1, negatives (mismatched) -> 0."""
        logits = torch.cat([self.forward(pos_pooled), self.forward(neg_pooled)])
        target = torch.cat([torch.ones(pos_pooled.size(0)),
                            torch.zeros(neg_pooled.size(0))]).to(logits.device)
        return F.binary_cross_entropy_with_logits(logits, target)

    def as_affinity(self, *_, **__):
        raise NotImplementedError(
            "PMM is a protein-molecule compatibility score, NOT a binding affinity. "
            "Do not interpret it as Kd/IC50 or as experimental potency.")

    @staticmethod
    def make_negative_pairs(complex_ids, *, seed=0):
        """Given per-row complex ids, return (prot_row, mol_row) index pairs that each
        cross complexes (leakage-safe: a protein is never paired with its own
        complex's molecule). Returns empty if fewer than 2 distinct complexes."""
        ids = np.asarray(complex_ids)
        n = len(ids)
        rng = np.random.default_rng(seed)
        pairs = []
        for i in range(n):
            others = np.where(ids != ids[i])[0]
            if len(others):
                pairs.append((i, int(rng.choice(others))))
        return pairs

    @staticmethod
    def mine_hard_negatives(similarity):
        """Hardest mismatched partner per row from a similarity matrix (diagonal =
        true pairs masked out). Returns (prot_idx, mol_idx) long tensors."""
        b = similarity.size(0)
        if b < 2:
            empty = torch.zeros(0, dtype=torch.long, device=similarity.device)
            return empty, empty
        masked = similarity.clone()
        masked.fill_diagonal_(float("-inf"))
        hard_mol = masked.argmax(dim=1)
        prot_idx = torch.arange(b, device=similarity.device)
        return prot_idx, hard_mol
