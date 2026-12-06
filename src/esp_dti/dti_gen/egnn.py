"""E(3)-equivariant graph neural network (M5), after Satorras et al. 2021.

Dense (mask-based) message passing suitable for the small graphs here (a ligand
of a few dozen atoms + a capped pocket context). Coordinate updates are
translation- and rotation-equivariant (they use only relative positions); scalar
features are invariant.

A boolean ``movable`` mask marks nodes whose coordinates may move (the ligand
atoms being generated); context nodes (the pocket) keep fixed coordinates but
still send messages — the standard structure-based-generation setup.
"""

from __future__ import annotations

import torch
from torch import nn


class EGNNLayer(nn.Module):
    def __init__(self, feat_dim: int, hidden_dim: int = 64, coord_scale: float = 1.0):
        super().__init__()
        self.coord_scale = coord_scale
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * feat_dim + 1, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(feat_dim + hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, feat_dim),
        )

    def forward(self, h, x, adj, movable):
        """h:(B,N,F) x:(B,N,3) adj:(B,N,N) bool edges, movable:(B,N) bool."""
        b, n, _ = h.shape
        hi = h.unsqueeze(2).expand(b, n, n, -1)
        hj = h.unsqueeze(1).expand(b, n, n, -1)
        diff = x.unsqueeze(2) - x.unsqueeze(1)                 # (B,N,N,3)
        dist2 = (diff ** 2).sum(-1, keepdim=True)             # (B,N,N,1)

        edge_in = torch.cat([hi, hj, dist2], dim=-1)
        m = self.edge_mlp(edge_in)                            # (B,N,N,H)
        a = adj.unsqueeze(-1).to(m.dtype)
        m = m * a

        # coordinate update (equivariant): sum over j of (xi - xj) * scalar(m_ij)
        coord_w = self.coord_mlp(m) * a                       # (B,N,N,1)
        denom = dist2 + 1.0                                   # stabilize by distance
        dx = (diff / denom * coord_w).sum(dim=2)              # (B,N,3)
        dx = dx * movable.unsqueeze(-1).to(dx.dtype)          # move ligand only
        x = x + self.coord_scale * dx

        # feature update (invariant)
        agg = m.sum(dim=2)                                    # (B,N,H)
        h = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        return h, x


class EGNN(nn.Module):
    def __init__(self, feat_dim: int, hidden_dim: int = 64, n_layers: int = 4,
                 coord_scale: float = 1.0):
        super().__init__()
        self.layers = nn.ModuleList(
            [EGNNLayer(feat_dim, hidden_dim, coord_scale) for _ in range(n_layers)]
        )

    def forward(self, h, x, adj, movable):
        for layer in self.layers:
            h, x = layer(h, x, adj, movable)
        return h, x


def build_adjacency(node_mask: torch.Tensor) -> torch.Tensor:
    """Fully-connected (no self-loops) adjacency among real nodes. node_mask:(B,N)."""
    _b, n = node_mask.shape
    pair = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)
    eye = torch.eye(n, dtype=torch.bool, device=node_mask.device).unsqueeze(0)
    return pair & ~eye
