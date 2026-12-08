"""BG2: token-level multimodal fusion.

Replaces the M3 cross-attention over learned *slots* (which hurt AUROC) with a
transformer over the **real** tokens from the encoders: protein residues, pocket
atoms, molecule atoms, tagged by a modality embedding and fused with key-padding
masks. The M3 ``CrossAttentionInteraction`` used ``ModalityProjector``'s BatchNorm,
unusable on variable-length token streams; this uses LayerNorm throughout.

Crucially the fusion consumes only the encoders' **invariant** features and never raw
coordinates, so the pooled conditioning vector it produces is E(3)-invariant — feeding
it into the coordinate network cannot break that network's equivariance (BG0 risk #4).
"""

from __future__ import annotations

import torch
from torch import nn

N_MODALITIES = 3  # 0 protein-residue, 1 pocket-atom, 2 molecule-atom


class FusionTransformer(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, n_layers: int = 2,
                 dim_ff: int = 128, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.modality_emb = nn.Embedding(N_MODALITIES, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=dim_ff, dropout=dropout,
            batch_first=True, norm_first=True)
        # norm_first=True is incompatible with the nested-tensor fast path; disable it
        # explicitly so variable-length token batches run without a runtime warning.
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)

    def forward(self, tokens, modality_ids, key_padding_mask=None):
        """tokens (B,T,d); modality_ids (B,T) long in [0,N_MODALITIES);
        key_padding_mask (B,T) bool, True = PAD (ignored). Returns fused (B,T,d) and a
        pooled conditioning vector (B,d) read from a prepended CLS token."""
        b, _t, _ = tokens.shape
        h = tokens + self.modality_emb(modality_ids)
        cls = self.cls.expand(b, 1, -1)
        h = torch.cat([cls, h], dim=1)                         # (B,1+T,d)
        if key_padding_mask is not None:
            pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool,
                                         device=tokens.device), key_padding_mask], dim=1)
        else:
            pad = None
        out = self.encoder(h, src_key_padding_mask=pad)
        return out[:, 1:, :], out[:, 0, :]                     # fused tokens, pooled CLS
