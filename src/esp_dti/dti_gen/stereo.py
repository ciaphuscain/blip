"""C2 / BG7: parity-sensitive geometry features (chirality).

The E(n)-equivariant message passing used throughout (``egnn.py``, ``graph3d.py``)
builds every edge feature from pairwise squared distances. Squared distance is
invariant under reflection, so the network is **O(3)-equivariant including reflections**
— it cannot tell a chiral molecule from its mirror image (confirmed negatively in
M6/M11). Distinguishing enantiomers needs a feature that is a *pseudoscalar*: invariant
under rotation and translation, but sign-flipping under reflection.

The signed volume (scalar triple product) of three edge vectors is exactly that. This
module provides it and a per-node aggregate over bonded neighbour triples, suitable as
an extra invariant-but-parity-sensitive input to a coordinate network. It is opt-in
(the baselines stay reflection-invariant); its only job is to make chirality
*representable*, with a test that fails on pure-distance features and passes here.
"""

from __future__ import annotations

import torch


def signed_volume(v1: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor) -> torch.Tensor:
    """Scalar triple product v1 · (v2 × v3), batched over leading dims.

    Rotation- and translation-invariant (translation cancels in edge vectors), and
    **sign-flipping under reflection** — the parity signal distances cannot carry."""
    return (v1 * torch.cross(v2, v3, dim=-1)).sum(dim=-1)


def parity_node_feature(x: torch.Tensor, bond_adj: torch.Tensor,
                        mask: torch.Tensor | None = None) -> torch.Tensor:
    """Per-node pseudoscalar: signed volume of a node's three lowest-index bonded
    neighbours (relative to the node).

    x: (B,N,3) coordinates; bond_adj: (B,N,N) bool bonded pairs; mask: (B,N) real
    nodes. Returns (B,N,1). Rotation/translation invariant, reflection-antisymmetric,
    and non-zero for a chiral centre. A *canonical* triple (lowest neighbour indices,
    which are fixed per molecule in this pipeline) is used rather than a symmetric sum
    over all triples — the latter cancels to zero on a symmetric tetrahedron and would
    erase the handedness. Nodes with fewer than three bonded neighbours contribute 0
    (achiral by this measure). Cheap for molecules (degree <= 4)."""
    b, n, _ = x.shape
    out = torch.zeros(b, n, 1, dtype=x.dtype, device=x.device)
    adj = bond_adj.bool()
    for bi in range(b):
        for i in range(n):
            if mask is not None and not bool(mask[bi, i]):
                continue
            nbr = torch.nonzero(adj[bi, i], as_tuple=False).flatten().tolist()
            if len(nbr) < 3:
                continue
            xi = x[bi, i]
            a, bb, cc = nbr[0], nbr[1], nbr[2]        # canonical lowest-index triple
            out[bi, i, 0] = signed_volume(x[bi, a] - xi, x[bi, bb] - xi, x[bi, cc] - xi)
    return out
