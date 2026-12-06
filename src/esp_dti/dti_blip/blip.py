"""ESP-DTI-BLIP extensions (M3): cross-attention interaction + ITM matching.

This builds on the M2 baseline (``ESPDTIModel``) with two BLIP-inspired,
independently-ablatable components. Everything runs on CPU and GPU; GPU changes
only speed.

Design (and its honest limits):
  * The M2 features are POOLED vectors per modality (drug 512, protein 512), so
    there is no native token sequence for classic BLIP cross-attention. We
    therefore expand each pooled vector into a small set of learned "slot"
    tokens (a linear map reshaped to n_tokens x d_model). These are learned
    slots, NOT semantic residues/atoms — restoring true token-level structure
    (ESM residues, atom graphs) is future work. This is stated in the M3 report.
  * align-then-match:
      - ITC (align): the M2 diagonal symmetric CLIP loss over pooled embeddings.
      - cross-attention (interact): drug slots attend to protein slots and vice
        versa; the fused representation is concatenated with the M2 MLP features
        before the final classifier — so it is a strictly additive component.
      - ITM (match): the SAME fused head is additionally trained on BLIP-style
        hard-negative mismatched pairs (drug_i, protein_j, i!=j) labelled
        non-interacting. Mining and labelling happen in the trainer; this module
        exposes ``forward_halves`` so arbitrary (drug, protein) combinations can
        be scored.

Assumption (documented): a mismatched in-batch pair is treated as a negative
(non-interacting). This is the usual contrastive-DTI assumption and can inject
false negatives; it is flagged in the report.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from esp_dti.dti_blip.model import ModalityProjector


class CrossAttentionInteraction(nn.Module):
    """Symmetric cross-attention between drug slot tokens and protein slot tokens.

    Each pooled modality vector -> n_tokens learned slots (d_model each). Drug
    slots attend to protein slots and vice versa (one MultiheadAttention block
    per direction + residual + FFN), then each side is mean-pooled over slots.
    Returns the concatenated (drug<-prot, prot<-drug) fused vector of size
    2*d_model.
    """

    def __init__(self, feature_dim: int, d_model: int = 128, n_tokens: int = 4,
                 n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.drug_to_tokens = nn.Linear(feature_dim, n_tokens * d_model)
        self.protein_to_tokens = nn.Linear(feature_dim, n_tokens * d_model)

        self.d2p = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.p2d = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_d = nn.LayerNorm(d_model)
        self.norm_p = nn.LayerNorm(d_model)
        self.ffn_d = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.ReLU(),
                                   nn.Linear(d_model * 2, d_model))
        self.ffn_p = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.ReLU(),
                                   nn.Linear(d_model * 2, d_model))

    @property
    def output_dim(self) -> int:
        return 2 * self.d_model

    def forward(self, drug_feat, protein_feat):
        b = drug_feat.size(0)
        d = self.drug_to_tokens(drug_feat).view(b, self.n_tokens, self.d_model)
        p = self.protein_to_tokens(protein_feat).view(b, self.n_tokens, self.d_model)

        d_att, _ = self.d2p(d, p, p)  # drug queries attend over protein slots
        d = self.norm_d(d + d_att)
        d = d + self.ffn_d(d)

        p_att, _ = self.p2d(p, d, d)  # protein queries attend over (updated) drug slots
        p = self.norm_p(p + p_att)
        p = p + self.ffn_p(p)

        return torch.cat([d.mean(dim=1), p.mean(dim=1)], dim=1)


class ESPDTIBlipModel(nn.Module):
    """M2 baseline + optional cross-attention fusion (ablatable).

    forward(x) and forward_halves(drug, protein) return a dict with:
      logits, similarity, drug_embed, protein_embed.
    The classifier combines the M2 MLP trunk features with the cross-attention
    fused vector (when enabled) before the final 2-logit layer.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dims=(512, 256, 128),
        dropout_rate: float = 0.2,
        projection_dim: int = 128,
        clip_temperature: float = 0.07,
        use_cross_attention: bool = True,
        ca_d_model: int = 128,
        ca_tokens: int = 4,
        ca_heads: int = 4,
    ):
        super().__init__()
        if input_dim % 2 != 0:
            raise ValueError(f"input_dim must be even; got {input_dim}")
        self.input_dim = input_dim
        self.feature_dim = input_dim // 2
        self.use_cross_attention = use_cross_attention

        self.drug_projector = ModalityProjector(self.feature_dim, projection_dim)
        self.protein_projector = ModalityProjector(self.feature_dim, projection_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1.0 / clip_temperature))

        hidden_dims = list(hidden_dims)
        trunk = [
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        ]
        for i in range(len(hidden_dims) - 1):
            trunk += [
                nn.Linear(hidden_dims[i], hidden_dims[i + 1]),
                nn.BatchNorm1d(hidden_dims[i + 1]),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ]
        self.trunk = nn.Sequential(*trunk)
        head_in = hidden_dims[-1]

        if use_cross_attention:
            self.cross_attn = CrossAttentionInteraction(
                self.feature_dim, d_model=ca_d_model, n_tokens=ca_tokens, n_heads=ca_heads,
                dropout=dropout_rate,
            )
            head_in += self.cross_attn.output_dim
        else:
            self.cross_attn = None

        self.head = nn.Linear(head_in, 2)

    def forward_halves(self, drug, protein):
        combined = torch.cat([drug, protein], dim=1)
        drug_embed = self.drug_projector(drug)
        protein_embed = self.protein_projector(protein)
        similarity = self.logit_scale.exp() * (drug_embed @ protein_embed.t())

        feats = self.trunk(combined)
        if self.cross_attn is not None:
            feats = torch.cat([feats, self.cross_attn(drug, protein)], dim=1)
        logits = self.head(feats)
        return {
            "logits": logits,
            "similarity": similarity,
            "drug_embed": drug_embed,
            "protein_embed": protein_embed,
        }

    def forward(self, x):
        return self.forward_halves(x[:, : self.feature_dim], x[:, self.feature_dim:])

    def compute_clip_loss(self, similarity):
        batch_size = similarity.size(0)
        if batch_size < 2:
            return similarity.new_zeros(())
        labels = torch.arange(batch_size, device=similarity.device)
        return (F.cross_entropy(similarity, labels) + F.cross_entropy(similarity.t(), labels)) / 2

    @staticmethod
    def mine_hard_negatives(similarity: torch.Tensor):
        """BLIP-style in-batch hard negatives from the drug-protein similarity.

        For each row i, pick the column j != i with the highest similarity: the
        hardest (most confusable) mismatched partner. Returns index tensors
        (drug_idx, protein_idx) for the mismatched pairs.
        """
        b = similarity.size(0)
        if b < 2:
            idx = torch.arange(b, device=similarity.device)
            return idx, idx
        sim = similarity.detach().clone()
        sim.fill_diagonal_(float("-inf"))
        hard_prot = sim.argmax(dim=1)       # for each drug, hardest protein
        hard_drug = sim.argmax(dim=0)       # for each protein, hardest drug
        drug_idx = torch.cat([torch.arange(b, device=similarity.device), hard_drug])
        prot_idx = torch.cat([hard_prot, torch.arange(b, device=similarity.device)])
        return drug_idx, prot_idx
