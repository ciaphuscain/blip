"""BG1: molecule-graph and protein-structure encoders.

* :class:`MolGraphEncoder` — a bond-featured message-passing network over the atom
  tokens from ``tokens.py``. Permutation-equivariant (node outputs follow any atom
  reordering) and chirality-sensitive (the atom features carry a signed chirality
  channel, so enantiomers encode differently — the property the coordinate EGNN
  lacks). Produces per-atom embeddings and a pooled graph embedding.
* :class:`ProtStructEncoder` — an E(3)-invariant pocket encoder: it consumes raw
  pocket atom types + coordinates and builds everything from pairwise distances, so
  its tokens are unchanged under rotation/translation of the pocket.

Both are CPU-first and single-example (batching is done by the caller / fusion).
"""

from __future__ import annotations

import torch
from torch import nn

from esp_dti.dti_blipgen.tokens import ATOM_FEAT_DIM, BOND_FEAT_DIM
from esp_dti.dti_gen.represent import N_POCKET_TYPES


class MolGraphEncoder(nn.Module):
    def __init__(self, d_model: int = 64, n_layers: int = 3,
                 atom_dim: int = ATOM_FEAT_DIM, bond_dim: int = BOND_FEAT_DIM):
        super().__init__()
        self.atom_in = nn.Linear(atom_dim, d_model)
        self.msg = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d_model + bond_dim, d_model), nn.SiLU(),
                          nn.Linear(d_model, d_model))
            for _ in range(n_layers)])
        self.upd = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU(),
                          nn.Linear(d_model, d_model))
            for _ in range(n_layers)])

    def forward(self, atom_feats, edge_index, edge_attr):
        """atom_feats (N,Fa); edge_index (2,E) long; edge_attr (E,Fb).
        Returns node_emb (N,d), graph_emb (d)."""
        h = self.atom_in(atom_feats)
        n = h.size(0)
        for msg, upd in zip(self.msg, self.upd):
            if edge_index.size(1) > 0:
                src, dst = edge_index[0], edge_index[1]
                m = msg(torch.cat([h[src], h[dst], edge_attr], dim=-1))  # (E,d)
                agg = h.new_zeros(n, h.size(1)).index_add_(0, dst, m)
            else:
                agg = h.new_zeros(n, h.size(1))
            h = h + upd(torch.cat([h, agg], dim=-1))
        graph = h.mean(dim=0) if n > 0 else h.new_zeros(h.size(1))
        return h, graph


def _rbf(d, n=16, dmax=10.0):
    centers = torch.linspace(0, dmax, n, device=d.device, dtype=d.dtype)
    width = dmax / n
    return torch.exp(-((d.unsqueeze(-1) - centers) ** 2) / (2 * width ** 2))


class ProtStructEncoder(nn.Module):
    """E(3)-invariant pocket encoder (everything from pairwise distances)."""

    def __init__(self, d_model: int = 64, n_layers: int = 2, n_rbf: int = 16):
        super().__init__()
        self.n_rbf = n_rbf
        self.type_emb = nn.Embedding(N_POCKET_TYPES, d_model)
        self.msg = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d_model + n_rbf, d_model), nn.SiLU(),
                          nn.Linear(d_model, d_model))
            for _ in range(n_layers)])

    def forward(self, pocket_types, pocket_coords):
        """pocket_types (M,) long; pocket_coords (M,3). Returns tokens (M,d).
        Invariant to rotation/translation: only pairwise distances enter."""
        m = pocket_types.size(0)
        h = self.type_emb(pocket_types.clamp(0, N_POCKET_TYPES - 1))
        if m == 0:
            return h
        d = torch.cdist(pocket_coords, pocket_coords)        # (M,M) invariant
        rbf = _rbf(d, self.n_rbf)                             # (M,M,n_rbf)
        for msg in self.msg:
            hi = h.unsqueeze(1).expand(m, m, -1)
            hj = h.unsqueeze(0).expand(m, m, -1)
            mm = msg(torch.cat([hi, hj, rbf], dim=-1))        # (M,M,d)
            h = h + mm.mean(dim=1)
        return h
