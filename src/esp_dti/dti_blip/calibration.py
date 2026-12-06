"""Calibration and uncertainty utilities (M3).

A DTI model's probabilities are only useful as hypotheses if they are
calibrated and carry an uncertainty estimate. We report:
  * ECE  — Expected Calibration Error (equal-width bins).
  * MCE  — Maximum Calibration Error.
  * Brier score.
  * reliability-curve data (bin confidence vs. empirical accuracy).
  * MC-dropout predictive mean + std (epistemic uncertainty), by keeping dropout
    active at inference and averaging T stochastic forward passes.

All CPU-friendly; nothing here needs a GPU.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import torch
from torch.utils.data import DataLoader


def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, n_bins: int = 10):
    """ECE/MCE + reliability data for the positive-class probability.

    Returns dict(ece, mce, brier, bins=[{lo,hi,conf,acc,count}, ...]).
    """
    labels = np.asarray(labels).astype(float)
    probs = np.asarray(probs).astype(float)
    # confidence of the predicted class (symmetric around 0.5 for binary)
    pred = (probs >= 0.5).astype(float)
    conf = np.where(pred == 1, probs, 1.0 - probs)
    correct = (pred == labels).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = mce = 0.0
    bins = []
    n = len(labels)
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        count = int(m.sum())
        if count == 0:
            bins.append({"lo": float(lo), "hi": float(hi), "conf": None,
                         "acc": None, "count": 0})
            continue
        bconf = float(conf[m].mean())
        bacc = float(correct[m].mean())
        gap = abs(bconf - bacc)
        ece += (count / n) * gap
        mce = max(mce, gap)
        bins.append({"lo": float(lo), "hi": float(hi), "conf": bconf,
                     "acc": bacc, "count": count})

    brier = float(np.mean((probs - labels) ** 2))
    return {"ece": float(ece), "mce": float(mce), "brier": brier, "bins": bins}


@torch.no_grad()
def mc_dropout_predict(model, dataset, device, *, passes: int = 20, batch_size: int = 128):
    """T stochastic forward passes with dropout ON. Returns (mean_prob, std_prob, labels)."""
    def _enable_dropout(m):
        for module in m.modules():
            if module.__class__.__name__.startswith("Dropout"):
                module.train()

    model.eval()
    _enable_dropout(model)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_mean, all_std, all_labels = [], [], []
    for X, y in loader:
        X = X.to(device)
        samples = []
        for _ in range(passes):
            out = model(X)
            logits = out["logits"] if isinstance(out, dict) else out
            samples.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        samples = np.stack(samples, axis=0)  # (T, B)
        all_mean.append(samples.mean(axis=0))
        all_std.append(samples.std(axis=0))
        all_labels.append(y.numpy())
    model.eval()
    return (np.concatenate(all_mean), np.concatenate(all_std), np.concatenate(all_labels))
