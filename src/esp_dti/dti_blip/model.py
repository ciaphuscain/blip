"""ESP-DTI baseline model (M2), faithful to the reference CLIPDrugTargetNN.

Architecture (recovered from github.com/qianwindfeng/ESP-DTI model.py):
  * Input x is the precomputed, standardized feature vector of size input_dim,
    split into equal halves: drug (first half) and target (second half).
  * Two ModalityProjectors (Linear -> BN -> ReLU -> Linear -> L2 norm) map each
    half to a projection_dim embedding for CLIP-style alignment.
  * similarity = exp(logit_scale) * drug_embed @ protein_embed.T  (learnable temp,
    init log(1/0.07)).
  * A classifier MLP over the concatenated halves outputs 2 logits (CE loss).

Reproduction notes (paper vs. released code):
  * The paper's Fig. 1 shows a self-attention+FFN block on top of ESM; the code
    has none (ESM is mean-pooled + truncated during feature extraction).
  * Cross-attention is present but commented out in the reference -> it is left
    here as an M3 extension flag (use_cross_attention), not part of M2.
  * The CLIP loss actually used in training is the diagonal symmetric InfoNCE
    (no labels), matching the paper's Eq. 6.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class ModalityProjector(nn.Module):
    """Linear -> BN -> ReLU -> Linear -> L2 normalize (reference ModalityProjector)."""

    def __init__(self, input_dim: int, projection_dim: int):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, projection_dim * 2),
            nn.BatchNorm1d(projection_dim * 2),
            nn.ReLU(),
            nn.Linear(projection_dim * 2, projection_dim),
        )

    def forward(self, x):
        return F.normalize(self.projector(x), dim=1)


class ESPDTIModel(nn.Module):
    """CLIP-style DTI classifier over precomputed drug||target features."""

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dims=(512, 256, 128),
        dropout_rate: float = 0.2,
        projection_dim: int = 128,
        clip_temperature: float = 0.07,
        use_cross_attention: bool = False,  # M3 extension; not used in M2
    ):
        super().__init__()
        if input_dim % 2 != 0:
            raise ValueError(f"input_dim must be even (drug||target halves); got {input_dim}")
        self.input_dim = input_dim
        self.feature_dim = input_dim // 2
        self.use_cross_attention = use_cross_attention

        self.drug_projector = ModalityProjector(self.feature_dim, projection_dim)
        self.protein_projector = ModalityProjector(self.feature_dim, projection_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1.0 / clip_temperature))

        hidden_dims = list(hidden_dims)
        layers = [
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        ]
        for i in range(len(hidden_dims) - 1):
            layers += [
                nn.Linear(hidden_dims[i], hidden_dims[i + 1]),
                nn.BatchNorm1d(hidden_dims[i + 1]),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ]
        layers.append(nn.Linear(hidden_dims[-1], 2))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x):
        drug = x[:, : self.feature_dim]
        target = x[:, self.feature_dim:]
        combined = torch.cat([drug, target], dim=1)

        drug_embed = self.drug_projector(drug)
        protein_embed = self.protein_projector(target)
        similarity = self.logit_scale.exp() * (drug_embed @ protein_embed.t())
        logits = self.classifier(combined)
        return {
            "logits": logits,
            "similarity": similarity,
            "drug_embed": drug_embed,
            "protein_embed": protein_embed,
        }

    def compute_clip_loss(self, similarity):
        """Diagonal symmetric InfoNCE (the branch used in reference training)."""
        batch_size = similarity.size(0)
        if batch_size < 2:
            return similarity.new_zeros(())
        labels = torch.arange(batch_size, device=similarity.device)
        loss_d = F.cross_entropy(similarity, labels)
        loss_p = F.cross_entropy(similarity.t(), labels)
        return (loss_d + loss_p) / 2
