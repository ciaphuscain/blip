"""Pocket-conditioned E(3)-equivariant diffusion (M5), EDM/DiffSBDD-style.

Joint DDPM over ligand atom coordinates (continuous) and atom-type one-hots
(continuous relaxation, argmaxed at the end). An EGNN denoiser predicts the
coordinate noise equivariantly and the type noise invariantly, conditioned on
the pocket as fixed context nodes.

Simplifications vs. canonical EDM (documented in the M5 report):
  * Coordinates are diffused directly in the fixed pocket-centered frame rather
    than in the zero-CoM subspace. The pocket gives a defined origin, so the
    conditional model learns absolute placement; this keeps the baseline simple.
  * Type one-hots are diffused as plain Gaussians in {0,1} (no EDM feature
    scaling). Adequate for a small-vocabulary baseline.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from esp_dti.dti_gen.egnn import EGNN, build_adjacency
from esp_dti.dti_gen.represent import N_LIGAND_TYPES, N_POCKET_TYPES


def cosine_beta_schedule(timesteps: int, s: float = 0.008):
    steps = timesteps + 1
    t = np.linspace(0, timesteps, steps) / timesteps
    acp = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    acp = acp / acp[0]
    betas = 1 - (acp[1:] / acp[:-1])
    return np.clip(betas, 1e-5, 0.999)


class PocketConditionedDenoiser(nn.Module):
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

    def forward(self, z_h, z_x, lig_mask, pocket_types, pocket_coords, pocket_mask, t_frac):
        """Return (eps_x (B,Nl,3), eps_h (B,Nl,T)) predicted noise on ligand."""
        b, nl, _ = z_x.shape
        te = self.time_mlp(t_frac.view(b, 1, 1).to(z_x.dtype))  # (B,1,F)
        hl = self.lig_in(z_h) + te                               # (B,Nl,F)
        hp = self.pocket_emb(pocket_types) + self.is_pocket + te  # (B,Mp,F)

        h = torch.cat([hl, hp], dim=1)
        x = torch.cat([z_x, pocket_coords], dim=1)
        node_mask = torch.cat([lig_mask, pocket_mask], dim=1)
        movable = torch.cat([lig_mask, torch.zeros_like(pocket_mask)], dim=1)
        adj = build_adjacency(node_mask)

        h_out, x_out = self.egnn(h, x, adj, movable)
        eps_x = (x_out - x)[:, :nl, :]            # equivariant coord displacement
        eps_h = self.type_out(h_out[:, :nl, :])   # invariant type noise
        return eps_x, eps_h


class PocketDiffusion(nn.Module):
    """DDPM wrapper: schedule buffers + training loss + ancestral sampling."""

    def __init__(self, denoiser: PocketConditionedDenoiser, timesteps: int = 500,
                 coord_norm: float = 3.0, coord_clamp: float = 10.0):
        super().__init__()
        self.denoiser = denoiser
        self.T = timesteps
        # coordinates are normalized by coord_norm (Å) so x0 ~ unit variance, the
        # regime DDPM assumes; sampled coords are rescaled back. coord_clamp bounds
        # the predicted x0 (in normalized units) to stabilize high-noise steps.
        self.coord_norm = coord_norm
        self.coord_clamp = coord_clamp
        betas = torch.tensor(cosine_beta_schedule(timesteps), dtype=torch.float32)
        acp = torch.cumprod(1.0 - betas, dim=0)
        acp_prev = torch.cat([torch.ones(1), acp[:-1]])
        self.register_buffer("betas", betas)
        self.register_buffer("acp", acp)
        self.register_buffer("acp_prev", acp_prev)
        self.register_buffer("sqrt_acp", torch.sqrt(acp))
        self.register_buffer("sqrt_one_minus_acp", torch.sqrt(1.0 - acp))
        # posterior q(x_{t-1}|x_t,x0): mean = c0*x0 + c1*x_t ; var = beta_tilde
        self.register_buffer("post_c0", torch.sqrt(acp_prev) * betas / (1.0 - acp))
        self.register_buffer("post_c1", torch.sqrt(1.0 - betas) * (1.0 - acp_prev) / (1.0 - acp))
        self.register_buffer("post_var", betas * (1.0 - acp_prev) / (1.0 - acp))

    def _noise(self, z0, t, mask):
        eps = torch.randn_like(z0) * mask
        sa = self.sqrt_acp[t].view(-1, *([1] * (z0.dim() - 1)))
        soma = self.sqrt_one_minus_acp[t].view(-1, *([1] * (z0.dim() - 1)))
        return sa * z0 + soma * eps, eps

    def loss(self, batch):
        """batch: dict with x0 (B,Nl,3), h0 (B,Nl,T one-hot float), lig_mask,
        pocket_types, pocket_coords, pocket_mask. Returns scalar loss + parts."""
        x0, h0, lig_mask = batch["x0"] / self.coord_norm, batch["h0"], batch["lig_mask"]
        b = x0.size(0)
        device = x0.device
        t = torch.randint(0, self.T, (b,), device=device)
        m3 = lig_mask.unsqueeze(-1).to(x0.dtype)
        mT = lig_mask.unsqueeze(-1).to(h0.dtype)
        zx, eps_x = self._noise(x0, t, m3)
        zh, eps_h = self._noise(h0, t, mT)

        pred_x, pred_h = self.denoiser(
            zh, zx, lig_mask, batch["pocket_types"], batch["pocket_coords"] / self.coord_norm,
            batch["pocket_mask"], t.float() / self.T)

        n = lig_mask.sum().clamp(min=1)
        lx = (((pred_x - eps_x) * m3) ** 2).sum() / (n * 3)
        lh = (((pred_h - eps_h) * mT) ** 2).sum() / (n * h0.size(-1))
        return lx + lh, {"loss_coord": lx.item(), "loss_type": lh.item()}

    @torch.no_grad()
    def sample(self, n_atoms, pocket_types, pocket_coords, pocket_mask, *,
               device="cpu", start_x=None, start_t=None, seed=None):
        """Ancestral sampling of a ligand of `n_atoms` atoms conditioned on a pocket.

        start_x/start_t enable reconstruction (noise a known ligand to start_t and
        denoise). Returns (coords (n_atoms,3), type_idx (n_atoms,))."""
        if seed is not None:
            torch.manual_seed(seed)
        lig_mask = torch.ones(1, n_atoms, dtype=torch.bool, device=device)
        pocket_coords = pocket_coords / self.coord_norm
        zx = torch.randn(1, n_atoms, 3, device=device)
        zh = torch.randn(1, n_atoms, N_LIGAND_TYPES, device=device)
        t_start = self.T - 1 if start_t is None else start_t
        if start_x is not None:
            # forward-noise the provided (normalized) x0 to t_start (reconstruction init)
            t = torch.tensor([t_start], device=device)
            zx, _ = self._noise(start_x.to(device) / self.coord_norm, t,
                                lig_mask.unsqueeze(-1).float())

        for i in reversed(range(t_start + 1)):
            t = torch.tensor([i], device=device)
            pred_x, pred_h = self.denoiser(zh, zx, lig_mask, pocket_types,
                                           pocket_coords, pocket_mask, t.float() / self.T)
            sa, soma = self.sqrt_acp[i], self.sqrt_one_minus_acp[i]
            # predict x0 from eps and CLAMP to a physical range (DDPM thresholding)
            x0_x = ((zx - soma * pred_x) / sa).clamp(-self.coord_clamp, self.coord_clamp)
            x0_h = ((zh - soma * pred_h) / sa).clamp(-self.coord_clamp, self.coord_clamp)
            mean_x = self.post_c0[i] * x0_x + self.post_c1[i] * zx
            mean_h = self.post_c0[i] * x0_h + self.post_c1[i] * zh
            if i > 0:
                sigma = torch.sqrt(self.post_var[i])
                zx = mean_x + sigma * torch.randn_like(zx)
                zh = mean_h + sigma * torch.randn_like(zh)
            else:
                zx, zh = mean_x, mean_h

        type_idx = zh[0].argmax(dim=-1).cpu().numpy()
        return (zx[0] * self.coord_norm).cpu().numpy(), type_idx
