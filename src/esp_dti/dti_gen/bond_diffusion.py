"""Pocket-conditioned diffusion that *also* generates bonds (M11).

M5's :class:`PocketDiffusion` diffused only atom coordinates and types; bonds
were guessed afterwards from distances, so the output was at best a single-bond
graph. This module adds the bond matrix as a jointly-diffused variable, so a
sample yields ``(coords, atom-types, bond-types)`` and decodes — via
:func:`esp_dti.dti_gen.bonds.decode_with_bonds` — to a real molecule with
double / triple / aromatic bonds.

Design (an incremental, honest extension of the M5 model, not a reimplementation
of a published SOTA system):

  * The E(3)-equivariant EGNN trunk is shared and unchanged: coordinate noise is
    predicted equivariantly, atom-type noise invariantly.
  * A **pairwise bond head** reads the trunk's final node features together with
    the pairwise squared distance (an E(3) invariant) and the current noisy bond
    state, and predicts the bond-type noise for every ligand atom pair. Its
    output is symmetrized, so the predicted bond matrix is symmetric by
    construction.
  * Bond-type one-hots are diffused as plain Gaussians (the same continuous
    relaxation already used for atom types) and argmaxed at the end.

Coupling between geometry, element and connectivity is carried by the shared
trunk and the joint loss, not by feeding bonds back into message passing — that
keeps the equivariance argument identical to M5's. The limitations this inherits
(direct-frame coords, Gaussian type relaxation) are documented in the M5/M11
reports.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from esp_dti.dti_gen.bonds import N_BOND_TYPES
from esp_dti.dti_gen.diffusion import cosine_beta_schedule
from esp_dti.dti_gen.egnn import EGNN, build_adjacency
from esp_dti.dti_gen.represent import N_LIGAND_TYPES, N_POCKET_TYPES


class BondConditionedDenoiser(nn.Module):
    """EGNN denoiser with an extra pairwise bond-type head."""

    def __init__(self, feat_dim: int = 64, hidden_dim: int = 64, n_layers: int = 4):
        super().__init__()
        self.feat_dim = feat_dim
        self.lig_in = nn.Linear(N_LIGAND_TYPES, feat_dim)
        self.pocket_emb = nn.Embedding(N_POCKET_TYPES, feat_dim)
        self.is_pocket = nn.Parameter(torch.zeros(1, 1, feat_dim))
        self.time_mlp = nn.Sequential(nn.Linear(1, feat_dim), nn.SiLU(),
                                      nn.Linear(feat_dim, feat_dim))
        self.egnn = EGNN(feat_dim, hidden_dim, n_layers)
        self.type_out = nn.Linear(feat_dim, N_LIGAND_TYPES)

        # pairwise bond head: (h_i, h_j, noisy-bond, dist^2) -> bond-type noise
        self.bond_in = nn.Linear(N_BOND_TYPES, feat_dim)
        self.bond_edge = nn.Sequential(
            nn.Linear(3 * feat_dim + 1, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.bond_out = nn.Linear(hidden_dim, N_BOND_TYPES)

    def forward(self, z_h, z_x, z_e, lig_mask, pocket_types, pocket_coords,
                pocket_mask, t_frac):
        """Return (eps_x (B,Nl,3), eps_h (B,Nl,T), eps_e (B,Nl,Nl,B_t)).

        eps_e is the predicted bond-type noise, symmetric in the pair axes."""
        b, nl, _ = z_x.shape
        te = self.time_mlp(t_frac.view(b, 1, 1).to(z_x.dtype))   # (B,1,F)
        hl = self.lig_in(z_h) + te                                # (B,Nl,F)
        hp = self.pocket_emb(pocket_types) + self.is_pocket + te  # (B,Mp,F)

        h = torch.cat([hl, hp], dim=1)
        x = torch.cat([z_x, pocket_coords], dim=1)
        node_mask = torch.cat([lig_mask, pocket_mask], dim=1)
        movable = torch.cat([lig_mask, torch.zeros_like(pocket_mask)], dim=1)
        adj = build_adjacency(node_mask)

        h_out, x_out = self.egnn(h, x, adj, movable)
        eps_x = (x_out - x)[:, :nl, :]            # equivariant coord displacement
        eps_h = self.type_out(h_out[:, :nl, :])   # invariant type noise

        # --- pairwise bond head (ligand-ligand pairs only) ---
        hl_out = h_out[:, :nl, :]                              # (B,Nl,F)
        hi = hl_out.unsqueeze(2).expand(b, nl, nl, -1)
        hj = hl_out.unsqueeze(1).expand(b, nl, nl, -1)
        lig_x = x_out[:, :nl, :]
        d2 = ((lig_x.unsqueeze(2) - lig_x.unsqueeze(1)) ** 2).sum(-1, keepdim=True)
        be = self.bond_in(z_e)                                 # (B,Nl,Nl,F)
        edge = torch.cat([hi, hj, be, d2], dim=-1)
        eps_e = self.bond_out(self.bond_edge(edge))            # (B,Nl,Nl,B_t)
        eps_e = 0.5 * (eps_e + eps_e.transpose(1, 2))          # symmetric
        return eps_x, eps_h, eps_e


class PocketBondDiffusion(nn.Module):
    """DDPM over ligand coordinates + atom-types + bond-types, pocket-conditioned."""

    def __init__(self, denoiser: BondConditionedDenoiser, timesteps: int = 500,
                 coord_norm: float = 3.0, coord_clamp: float = 10.0,
                 bonded_weight: float = 1.0):
        super().__init__()
        self.denoiser = denoiser
        self.T = timesteps
        self.coord_norm = coord_norm
        self.coord_clamp = coord_clamp
        # A bond matrix is ~95% "none" (N bonds among N^2 pairs), so an unweighted
        # loss collapses to predicting no bonds and samples fall apart into
        # disconnected atoms. Upweighting the pairs that truly carry a bond
        # (class-balancing, as in MiDi) makes the model commit to bonds.
        self.bonded_weight = bonded_weight
        betas = torch.tensor(cosine_beta_schedule(timesteps), dtype=torch.float32)
        acp = torch.cumprod(1.0 - betas, dim=0)
        acp_prev = torch.cat([torch.ones(1), acp[:-1]])
        self.register_buffer("betas", betas)
        self.register_buffer("acp", acp)
        self.register_buffer("acp_prev", acp_prev)
        self.register_buffer("sqrt_acp", torch.sqrt(acp))
        self.register_buffer("sqrt_one_minus_acp", torch.sqrt(1.0 - acp))
        self.register_buffer("post_c0", torch.sqrt(acp_prev) * betas / (1.0 - acp))
        self.register_buffer("post_c1",
                             torch.sqrt(1.0 - betas) * (1.0 - acp_prev) / (1.0 - acp))
        self.register_buffer("post_var", betas * (1.0 - acp_prev) / (1.0 - acp))

    def _noise(self, z0, t, mask):
        eps = torch.randn_like(z0) * mask
        sa = self.sqrt_acp[t].view(-1, *([1] * (z0.dim() - 1)))
        soma = self.sqrt_one_minus_acp[t].view(-1, *([1] * (z0.dim() - 1)))
        return sa * z0 + soma * eps, eps

    @staticmethod
    def _pair_mask(lig_mask):
        """(B,Nl,Nl,1) float mask over real ligand pairs, diagonal excluded."""
        _b, nl = lig_mask.shape
        pair = lig_mask.unsqueeze(2) & lig_mask.unsqueeze(1)
        eye = torch.eye(nl, dtype=torch.bool, device=lig_mask.device).unsqueeze(0)
        return (pair & ~eye).unsqueeze(-1).to(torch.float32)

    def loss(self, batch):
        """batch adds ``e0`` (B,Nl,Nl,B_t one-hot float) to the M5 fields."""
        x0 = batch["x0"] / self.coord_norm
        h0, e0, lig_mask = batch["h0"], batch["e0"], batch["lig_mask"]
        b = x0.size(0)
        device = x0.device
        t = torch.randint(0, self.T, (b,), device=device)
        m3 = lig_mask.unsqueeze(-1).to(x0.dtype)
        mT = lig_mask.unsqueeze(-1).to(h0.dtype)
        me = self._pair_mask(lig_mask)
        zx, eps_x = self._noise(x0, t, m3)
        zh, eps_h = self._noise(h0, t, mT)
        ze, eps_e = self._noise(e0, t, me)

        pred_x, pred_h, pred_e = self.denoiser(
            zh, zx, ze, lig_mask, batch["pocket_types"],
            batch["pocket_coords"] / self.coord_norm, batch["pocket_mask"],
            t.float() / self.T)

        n = lig_mask.sum().clamp(min=1)
        lx = (((pred_x - eps_x) * m3) ** 2).sum() / (n * 3)
        lh = (((pred_h - eps_h) * mT) ** 2).sum() / (n * h0.size(-1))
        # per-pair weight: upweight pairs that truly carry a bond (class != "none")
        bonded = (e0[..., 0] < 0.5).unsqueeze(-1).to(e0.dtype)      # (B,Nl,Nl,1)
        w = me * (1.0 + (self.bonded_weight - 1.0) * bonded)
        le = ((pred_e - eps_e) ** 2 * w).sum() / (w.sum().clamp(min=1) * e0.size(-1))
        return lx + lh + le, {"loss_coord": lx.item(), "loss_type": lh.item(),
                              "loss_bond": le.item()}

    @torch.no_grad()
    def sample(self, n_atoms, pocket_types, pocket_coords, pocket_mask, *,
               device="cpu", seed=None, start_coords=None, start_type_idx=None,
               start_bond_matrix=None, start_t=None):
        """Ancestral sampling. Returns (coords (n,3), type_idx (n,),
        bond_matrix (n,n) int over bond-type indices).

        Reconstruction / partial-noise mode: pass ``start_coords`` (n,3) and,
        optionally, ``start_type_idx`` (n,) and ``start_bond_matrix`` (n,n)
        together with ``start_t`` (0<start_t<=T). The real pose is forward-noised
        to level ``start_t`` and denoised from there, so generation starts from a
        connected geometry instead of a diffuse Gaussian cloud. Any channel whose
        seed is omitted starts from pure noise at the same level.
        """
        if seed is not None:
            torch.manual_seed(seed)
        lig_mask = torch.ones(1, n_atoms, dtype=torch.bool, device=device)
        me = self._pair_mask(lig_mask)
        pocket_coords = pocket_coords / self.coord_norm

        reconstruct = start_coords is not None or start_type_idx is not None \
            or start_bond_matrix is not None
        if reconstruct:
            if start_t is None or not (0 < start_t <= self.T):
                raise ValueError("start_t must be in (0, T] for reconstruction")
            t0 = torch.tensor([start_t - 1], device=device)
            m3 = lig_mask.unsqueeze(-1).to(torch.float32)
            mT = lig_mask.unsqueeze(-1).to(torch.float32)
            if start_coords is not None:
                x0 = (torch.as_tensor(start_coords, dtype=torch.float32,
                                      device=device).view(1, n_atoms, 3)
                      / self.coord_norm)
                zx, _ = self._noise(x0, t0, m3)
            else:
                zx = torch.randn(1, n_atoms, 3, device=device)
            if start_type_idx is not None:
                ti = torch.as_tensor(start_type_idx, dtype=torch.long,
                                     device=device).view(n_atoms)
                h0 = torch.zeros(1, n_atoms, N_LIGAND_TYPES, device=device)
                h0[0, torch.arange(n_atoms), ti] = 1.0
                zh, _ = self._noise(h0, t0, mT)
            else:
                zh = torch.randn(1, n_atoms, N_LIGAND_TYPES, device=device)
            if start_bond_matrix is not None:
                bi = torch.as_tensor(start_bond_matrix, dtype=torch.long,
                                     device=device).view(n_atoms, n_atoms)
                e0 = torch.zeros(1, n_atoms, n_atoms, N_BOND_TYPES, device=device)
                e0.scatter_(-1, bi.view(1, n_atoms, n_atoms, 1), 1.0)
                ze, _ = self._noise(e0, t0, me)
                ze = 0.5 * (ze + ze.transpose(1, 2))
            else:
                ze = torch.randn(1, n_atoms, n_atoms, N_BOND_TYPES,
                                 device=device) * me
                ze = 0.5 * (ze + ze.transpose(1, 2))
            steps = reversed(range(start_t))
        else:
            zx = torch.randn(1, n_atoms, 3, device=device)
            zh = torch.randn(1, n_atoms, N_LIGAND_TYPES, device=device)
            ze = torch.randn(1, n_atoms, n_atoms, N_BOND_TYPES, device=device) * me
            ze = 0.5 * (ze + ze.transpose(1, 2))
            steps = reversed(range(self.T))

        for i in steps:
            t = torch.tensor([i], device=device)
            pred_x, pred_h, pred_e = self.denoiser(
                zh, zx, ze, lig_mask, pocket_types, pocket_coords, pocket_mask,
                t.float() / self.T)
            sa, soma = self.sqrt_acp[i], self.sqrt_one_minus_acp[i]
            cc = self.coord_clamp
            x0_x = ((zx - soma * pred_x) / sa).clamp(-cc, cc)
            x0_h = ((zh - soma * pred_h) / sa).clamp(-cc, cc)
            x0_e = ((ze - soma * pred_e) / sa).clamp(-cc, cc)
            mean_x = self.post_c0[i] * x0_x + self.post_c1[i] * zx
            mean_h = self.post_c0[i] * x0_h + self.post_c1[i] * zh
            mean_e = self.post_c0[i] * x0_e + self.post_c1[i] * ze
            if i > 0:
                sigma = torch.sqrt(self.post_var[i])
                zx = mean_x + sigma * torch.randn_like(zx)
                zh = mean_h + sigma * torch.randn_like(zh)
                ze = (mean_e + sigma * torch.randn_like(ze)) * me
                ze = 0.5 * (ze + ze.transpose(1, 2))
            else:
                zx, zh, ze = mean_x, mean_h, mean_e * me

        type_idx = zh[0].argmax(dim=-1).cpu().numpy()
        e = 0.5 * (ze + ze.transpose(1, 2))
        bond_logits = e[0].cpu().numpy()                      # (n,n,B_t)
        bond_matrix = bond_logits.argmax(axis=-1).astype(np.int64)
        np.fill_diagonal(bond_matrix, 0)
        bond_matrix = np.triu(bond_matrix) + np.triu(bond_matrix, 1).T
        coords = (zx[0] * self.coord_norm).cpu().numpy()
        return coords, type_idx, bond_matrix
