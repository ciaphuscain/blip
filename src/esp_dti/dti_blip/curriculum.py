"""Progressive Sample Selection curriculum (M2), faithful to the reference
ProgressiveSampleManager (github.com/qianwindfeng/ESP-DTI model.py).

Hard-first curriculum: periodically score the current training pool with the
model, move HIGH-confidence (easy) samples out, keep LOW-confidence (hard) ones.
If too few were filtered, lower the confidence threshold. If the pool shrinks
below ``min_remaining_ratio`` of the full set, recall easy samples back toward
``target_recall_ratio`` (keeping the positive/negative balance).

Recovered defaults (code is ground truth; note these differ from the paper,
which states a 0.5 threshold floor): initial_threshold 0.9, threshold_decay 0.1,
min_threshold 0.6, min_remaining_ratio 0.5, target_recall_ratio 0.7.
Confidence = softmax probability of the TRUE class.
"""

from __future__ import annotations

import random

import torch
from torch.utils.data import DataLoader, Subset


class ProgressiveSampleManager:
    def __init__(
        self,
        dataset,
        *,
        initial_threshold: float = 0.9,
        threshold_decay: float = 0.1,
        min_threshold: float = 0.6,
        min_remaining_ratio: float = 0.5,
        target_recall_ratio: float = 0.7,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.current_threshold = initial_threshold
        self.threshold_decay = threshold_decay
        self.min_threshold = min_threshold
        self.min_remaining_ratio = min_remaining_ratio
        self.target_recall_ratio = target_recall_ratio
        self.rng = random.Random(seed)

        self.n_total = len(dataset)
        self.remaining_indices = list(range(self.n_total))
        self.easy_positive_indices: list[int] = []
        self.easy_negative_indices: list[int] = []
        self.recalled_indices: list[int] = []

    def get_training_indices(self):
        return self.remaining_indices

    @torch.no_grad()
    def update_samples(self, model, device, batch_size: int = 64) -> bool:
        current_ratio = len(self.remaining_indices) / self.n_total
        if current_ratio < self.min_remaining_ratio:
            self._recall_samples()
            return False

        loader = DataLoader(Subset(self.dataset, self.remaining_indices),
                            batch_size=batch_size, shuffle=False)
        was_training = model.training
        model.eval()
        probs_all, labels_all = [], []
        for X, y in loader:
            X = X.to(device)
            out = model(X)
            logits = out["logits"] if isinstance(out, dict) else out
            probs_all.append(torch.softmax(logits, dim=1).cpu())
            labels_all.append(y)
        if was_training:
            model.train()
        probs = torch.cat(probs_all, dim=0)
        labels = torch.cat(labels_all, dim=0)

        new_remaining, new_pos, new_neg = [], [], []
        for i, idx in enumerate(self.remaining_indices):
            label = int(labels[i].item())
            conf = probs[i, label].item()
            if conf >= self.current_threshold:
                (new_pos if label == 1 else new_neg).append(idx)
            else:
                new_remaining.append(idx)

        self.easy_positive_indices.extend(new_pos)
        self.easy_negative_indices.extend(new_neg)
        self.remaining_indices = new_remaining

        if len(new_pos) + len(new_neg) < 0.05 * self.n_total:
            self.current_threshold = max(self.current_threshold - self.threshold_decay,
                                         self.min_threshold)

        if len(self.remaining_indices) / self.n_total < self.min_remaining_ratio:
            self._recall_samples()
        return True

    def _recall_samples(self):
        current_ratio = len(self.remaining_indices) / self.n_total
        if current_ratio >= self.target_recall_ratio:
            return
        recall_needed = int(self.n_total * self.target_recall_ratio) - len(self.remaining_indices)
        available = len(self.easy_positive_indices) + len(self.easy_negative_indices)
        recall_count = min(recall_needed, available)
        if recall_count <= 0:
            return

        pos_ratio = len(self.easy_positive_indices) / max(available, 1)
        recall_pos = min(int(recall_count * pos_ratio), len(self.easy_positive_indices))
        recall_neg = min(recall_count - recall_pos, len(self.easy_negative_indices))

        pos_idx = self.rng.sample(self.easy_positive_indices, recall_pos) if recall_pos > 0 else []
        neg_idx = self.rng.sample(self.easy_negative_indices, recall_neg) if recall_neg > 0 else []
        pos_set, neg_set = set(pos_idx), set(neg_idx)
        self.easy_positive_indices = [i for i in self.easy_positive_indices if i not in pos_set]
        self.easy_negative_indices = [i for i in self.easy_negative_indices if i not in neg_set]

        recalled = pos_idx + neg_idx
        self.remaining_indices.extend(recalled)
        self.recalled_indices.extend(recalled)

    def get_contrastive_batch(self, batch_size: int = 32):
        """Easy pos+neg batch (for the 0.5*CE term) plus a contrast batch."""
        n_pos = min(batch_size // 2, len(self.easy_positive_indices))
        n_neg = min(batch_size // 2, len(self.easy_negative_indices))
        if n_pos == 0 or n_neg == 0:
            return None, None, None, None
        pos_idx = self.rng.sample(self.easy_positive_indices, n_pos)
        neg_idx = self.rng.sample(self.easy_negative_indices, n_neg)
        if len(self.remaining_indices) > batch_size:
            contrast_idx = self.rng.sample(self.remaining_indices, batch_size)
        else:
            contrast_idx = self.remaining_indices
        easy_idx = pos_idx + neg_idx
        X_easy = torch.stack([self.dataset[i][0] for i in easy_idx])
        y_easy = torch.stack([self.dataset[i][1] for i in easy_idx])
        X_contrast = torch.stack([self.dataset[i][0] for i in contrast_idx])
        y_contrast = torch.stack([self.dataset[i][1] for i in contrast_idx])
        return X_easy, y_easy, X_contrast, y_contrast
