"""Pocket-conditioned conditional flow matching / rectified flow (M6).

A straight-line (rectified) flow-matching alternative to the M5 DDPM, built on
the *same* E(3)-equivariant pocket-conditioned network (`PocketConditionedDenoiser`),
reused here as a velocity field rather than a noise predictor. This lets M6 run a
genuine head-to-head of two generative formulations with the architecture and
data held fixed — the only change is the training objective and the sampler.

Formulation (Lipman et al. 2023; Liu et al. "rectified flow" 2023):
  * data endpoint  z1 = (coords, type one-hot), noise endpoint z0 ~ N(0, I).
  * linear path     z_t = (1 - t) z0 + t z1,   t ∈ [0, 1]  (t=0 noise, t=1 data).
  * target velocity dz_t/dt = z1 - z0  (constant along the straight path).
  * objective       E || v_θ(z_t, t) - (z1 - z0) ||².
  * sampling        Euler-integrate dz/dt = v_θ from t=0 (noise) to t=1 (data).

Equivariance. The coordinate head returns a *displacement* (x_out - x), which is
rotation-equivariant and translation-invariant — exactly how a velocity vector
field must transform. The network is equivariant by construction (see egnn.py),
so the learned field, and therefore every ODE trajectory, is equivariant; the
per-sample target (z1 - z0) need not be, since the optimum is the equivariant
conditional expectation E[z1 - z0 | z_t]. Coordinates are normalized by
`coord_norm` (as in the DDPM) so the two methods see identical scaling.
"""

from __future__ import annotations

import torch
from torch import nn

from esp_dti.dti_gen.diffusion import PocketConditionedDenoiser
from esp_dti.dti_gen.represent import N_LIGAND_TYPES


class PocketFlow(nn.Module):
    """Conditional flow-matching wrapper around a PocketConditionedDenoiser.

    Mirrors PocketDiffusion's (loss, sample) surface so the Generator can swap
    between them with one flag. `n_steps` is the Euler-integration budget; it also
    discretizes `start_t` for reconstruction so run scripts can address both
    methods with the same integer step index.
    """

    def __init__(self, denoiser: PocketConditionedDenoiser, timesteps: int = 100,
                 coord_norm: float = 3.0, coord_clamp: float = 10.0):
        super().__init__()
        self.denoiser = denoiser
        self.n_steps = timesteps
        self.coord_norm = coord_norm
        self.coord_clamp = coord_clamp

    def loss(self, batch):
        """Flow-matching regression loss. batch keys as in PocketDiffusion.loss."""
        x1 = batch["x0"] / self.coord_norm          # data coords (normalized)
        h1 = batch["h0"]                             # data type one-hots
        lig_mask = batch["lig_mask"]
        b = x1.size(0)
        device = x1.device

        m3 = lig_mask.unsqueeze(-1).to(x1.dtype)
        mT = lig_mask.unsqueeze(-1).to(h1.dtype)
        x0 = torch.randn_like(x1) * m3               # noise endpoint
        h0 = torch.randn_like(h1) * mT
        t = torch.rand(b, device=device)             # uniform path position
        tb = t.view(b, 1, 1)

        zx = (1.0 - tb) * x0 + tb * x1               # interpolant on straight path
        zh = (1.0 - tb) * h0 + tb * h1
        vx_tgt = (x1 - x0) * m3                      # constant target velocity
        vh_tgt = (h1 - h0) * mT

        pred_x, pred_h = self.denoiser(
            zh, zx, lig_mask, batch["pocket_types"],
            batch["pocket_coords"] / self.coord_norm, batch["pocket_mask"], t)

        n = lig_mask.sum().clamp(min=1)
        lx = (((pred_x - vx_tgt) * m3) ** 2).sum() / (n * 3)
        lh = (((pred_h - vh_tgt) * mT) ** 2).sum() / (n * h1.size(-1))
        return lx + lh, {"loss_coord": lx.item(), "loss_type": lh.item()}

    @torch.no_grad()
    def sample(self, n_atoms, pocket_types, pocket_coords, pocket_mask, *,
               device="cpu", start_x=None, start_t=None, seed=None):
        """Euler-integrate the velocity field from noise (t=0) to data (t=1).

        For reconstruction, `start_x` (a known ligand) is noised to a path
        position t0 and integration resumes there. `start_t` is the DDPM-style
        integer step index in [0, n_steps]; to match the diffusion convention
        (larger start_t = more corruption) it maps to t0 = 1 - start_t/n_steps.
        Returns (coords (n_atoms,3), type_idx (n_atoms,))."""
        if seed is not None:
            torch.manual_seed(seed)
        lig_mask = torch.ones(1, n_atoms, dtype=torch.bool, device=device)
        pocket_coords = pocket_coords / self.coord_norm

        zx = torch.randn(1, n_atoms, 3, device=device)
        zh = torch.randn(1, n_atoms, N_LIGAND_TYPES, device=device)
        t0 = 0.0
        if start_x is not None and start_t is not None:
            t0 = max(0.0, min(1.0, 1.0 - start_t / self.n_steps))
            x1 = start_x.to(device) / self.coord_norm
            zx = (1.0 - t0) * torch.randn_like(x1) + t0 * x1   # noise real ligand to t0

        remaining = max(1, round(self.n_steps * (1.0 - t0)))
        dt = (1.0 - t0) / remaining
        for k in range(remaining):
            t = torch.full((1,), t0 + k * dt, device=device)
            vx, vh = self.denoiser(zh, zx, lig_mask, pocket_types, pocket_coords,
                                   pocket_mask, t)
            zx = (zx + vx * dt).clamp(-self.coord_clamp, self.coord_clamp)
            zh = zh + vh * dt

        type_idx = zh[0].argmax(dim=-1).cpu().numpy()
        return (zx[0] * self.coord_norm).cpu().numpy(), type_idx
