"""Generator interface for the M5 baseline: train / sample / reconstruct.

Wraps the pocket-conditioned diffusion model. Behind this one interface the
generative formulation can later be swapped (flow-matching, autoregressive) — the
roadmap's M6 intent. CPU-first; GPU only changes speed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from esp_dti.common.device import resolve_device
from esp_dti.common.seeding import seed_everything
from esp_dti.dti_gen.bond_diffusion import BondConditionedDenoiser, PocketBondDiffusion
from esp_dti.dti_gen.bonds import N_BOND_TYPES
from esp_dti.dti_gen.diffusion import PocketConditionedDenoiser, PocketDiffusion
from esp_dti.dti_gen.flow import PocketFlow
from esp_dti.dti_gen.represent import N_LIGAND_TYPES
from esp_dti.dti_gen.size_prior import SizePrior


@dataclass
class GenConfig:
    pocket_context_k: int = 64     # nearest pocket atoms used as context
    feat_dim: int = 64
    hidden_dim: int = 64
    n_layers: int = 4
    timesteps: int = 500
    epochs: int = 100
    lr: float = 1e-3
    batch_size: int = 8
    method: str = "diffusion"      # "diffusion" (DDPM) | "flow" | "bonds" (joint bond DDPM)
    device: str = "cpu"
    seed: int = 42


def _nearest_pocket(example, k: int):
    lig_centroid = example.ligand_coords.mean(axis=0)
    d = np.linalg.norm(example.pocket_coords - lig_centroid, axis=1)
    idx = np.argsort(d)[:k]
    return example.pocket_coords[idx], example.pocket_types[idx]


def make_batch(examples, k: int, device: str, *, with_bonds: bool = False):
    nl = max(e.n_ligand for e in examples)
    mp = min(k, max(e.n_pocket for e in examples))
    b = len(examples)
    x0 = np.zeros((b, nl, 3)); h0 = np.zeros((b, nl, N_LIGAND_TYPES))
    lig_mask = np.zeros((b, nl), dtype=bool)
    pc = np.zeros((b, mp, 3)); pt = np.zeros((b, mp), dtype=np.int64)
    pmask = np.zeros((b, mp), dtype=bool)
    e0 = np.zeros((b, nl, nl, N_BOND_TYPES)) if with_bonds else None
    for i, e in enumerate(examples):
        n = e.n_ligand
        x0[i, :n] = e.ligand_coords
        h0[i, np.arange(n), e.ligand_types] = 1.0
        lig_mask[i, :n] = True
        if with_bonds:
            bm = e.bond_types
            if bm is None:
                raise ValueError(f"example {e.pdb_id} has no bond_types for method='bonds'")
            ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            e0[i, ii, jj, bm] = 1.0
        pcoords, ptypes = _nearest_pocket(e, mp)
        m = len(ptypes)
        pc[i, :m] = pcoords; pt[i, :m] = ptypes; pmask[i, :m] = True
    f = lambda a: torch.tensor(a, device=device)
    batch = {
        "x0": f(x0).float(), "h0": f(h0).float(), "lig_mask": f(lig_mask),
        "pocket_coords": f(pc).float(), "pocket_types": f(pt), "pocket_mask": f(pmask),
    }
    if with_bonds:
        batch["e0"] = f(e0).float()
    return batch


class Generator:
    def __init__(self, cfg: GenConfig | None = None):
        self.cfg = cfg or GenConfig()
        self.device = resolve_device(self.cfg.device)
        self.with_bonds = self.cfg.method == "bonds"
        if self.with_bonds:
            denoiser = BondConditionedDenoiser(self.cfg.feat_dim, self.cfg.hidden_dim,
                                               self.cfg.n_layers)
            self.model = PocketBondDiffusion(denoiser,
                                             timesteps=self.cfg.timesteps).to(self.device)
        else:
            denoiser = PocketConditionedDenoiser(self.cfg.feat_dim, self.cfg.hidden_dim,
                                                 self.cfg.n_layers)
            if self.cfg.method == "flow":
                self.model = PocketFlow(denoiser, timesteps=self.cfg.timesteps).to(self.device)
            elif self.cfg.method == "diffusion":
                self.model = PocketDiffusion(denoiser,
                                             timesteps=self.cfg.timesteps).to(self.device)
            else:
                raise ValueError(f"unknown method {self.cfg.method!r} (diffusion|flow|bonds)")
        self.size_prior: SizePrior | None = None

    def train(self, examples, *, verbose: bool = False):
        seed_everything(self.cfg.seed)
        self.size_prior = SizePrior.fit(examples)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr)
        rng = np.random.default_rng(self.cfg.seed)
        history = []
        for epoch in range(self.cfg.epochs):
            order = rng.permutation(len(examples))
            self.model.train()
            tot = 0.0
            nb = 0
            for s in range(0, len(order), self.cfg.batch_size):
                idx = order[s:s + self.cfg.batch_size]
                batch = make_batch([examples[i] for i in idx], self.cfg.pocket_context_k,
                                   self.device, with_bonds=self.with_bonds)
                loss, _ = self.model.loss(batch)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item(); nb += 1
            rec = {"epoch": epoch, "loss": round(tot / max(nb, 1), 4)}
            history.append(rec)
            if verbose and (epoch % max(1, self.cfg.epochs // 10) == 0 or epoch == self.cfg.epochs - 1):
                print(f"  epoch {epoch:4d} loss {rec['loss']:.4f}")
        return history

    def _pocket_tensors(self, example):
        pc, pt = _nearest_pocket(example, self.cfg.pocket_context_k)
        m = len(pt)
        return (torch.tensor(pc, device=self.device).float().unsqueeze(0),
                torch.tensor(pt, device=self.device).unsqueeze(0),
                torch.ones(1, m, dtype=torch.bool, device=self.device))

    def sample(self, example, n_atoms: int | None = None, *, use_size_prior: bool = False,
               seed=None):
        """Sample a ligand conditioned on example's pocket. Returns (coords, type_idx).

        Atom count precedence: explicit `n_atoms` > size prior (if `use_size_prior`
        and a prior was fit during train) > the reference ligand's count. The size
        prior makes sampling self-contained (no need to be told the molecule size).
        """
        self.model.eval()
        if n_atoms is not None:
            n = n_atoms
        elif use_size_prior and self.size_prior is not None:
            rng = np.random.default_rng(seed)
            n = self.size_prior.sample(example.n_pocket, rng)
        else:
            n = example.n_ligand
        pc, pt, pmask = self._pocket_tensors(example)
        return self.model.sample(n, pt, pc, pmask, device=self.device, seed=seed)

    def sample_bonds(self, example, n_atoms: int | None = None, *,
                     use_size_prior: bool = False, seed=None):
        """Sample a *bonded* molecule (method='bonds'): returns (coords (n,3),
        type_idx (n,), bond_matrix (n,n))."""
        if not self.with_bonds:
            raise ValueError("sample_bonds requires GenConfig(method='bonds')")
        self.model.eval()
        if n_atoms is not None:
            n = n_atoms
        elif use_size_prior and self.size_prior is not None:
            n = self.size_prior.sample(example.n_pocket, np.random.default_rng(seed))
        else:
            n = example.n_ligand
        pc, pt, pmask = self._pocket_tensors(example)
        return self.model.sample(n, pt, pc, pmask, device=self.device, seed=seed)

    def reconstruct_bonds(self, example, *, start_t: int | None = None, seed=None,
                          seed_coords=True, seed_types=True, seed_bonds=True):
        """Bond-model variant generation: forward-noise the real ligand pose
        (coords, atom types, bond matrix) to ``start_t`` then denoise, so the
        sample starts from a connected geometry. Returns (coords, type_idx,
        bond_matrix). Channels with their ``seed_*`` flag off start from noise.
        """
        if not self.with_bonds:
            raise ValueError("reconstruct_bonds requires GenConfig(method='bonds')")
        if example.bond_types is None:
            raise ValueError("example has no bond_types to seed from")
        self.model.eval()
        pc, pt, pmask = self._pocket_tensors(example)
        st = start_t if start_t is not None else self.cfg.timesteps // 2
        return self.model.sample(
            example.n_ligand, pt, pc, pmask, device=self.device, seed=seed,
            start_t=st,
            start_coords=example.ligand_coords if seed_coords else None,
            start_type_idx=example.ligand_types if seed_types else None,
            start_bond_matrix=example.bond_types if seed_bonds else None)

    def reconstruct(self, example, *, start_t: int | None = None, seed=None):
        """Noise the real ligand to start_t then denoise; return (coords, type_idx, rmsd)."""
        return self.reconstruct_cross(example, example, start_t=start_t, seed=seed)

    def reconstruct_cross(self, lig_example, pocket_example, *, start_t: int | None = None,
                          seed=None):
        """Noise `lig_example`'s ligand, then denoise it conditioned on
        `pocket_example`'s pocket; RMSD is to the original ligand pose.

        When the two examples differ this is the pocket-conditioning counterfactual:
        holding the ligand and the noise fixed, only the conditioning pocket
        changes, so any RMSD gap between the correct pocket (self) and a wrong one
        (cross) is attributable to the pocket conditioning — direct evidence of
        whether changing the pocket changes the output."""
        self.model.eval()
        pc, pt, pmask = self._pocket_tensors(pocket_example)
        x0 = torch.tensor(lig_example.ligand_coords, device=self.device).float().unsqueeze(0)
        st = start_t if start_t is not None else self.cfg.timesteps // 2
        coords, type_idx = self.model.sample(lig_example.n_ligand, pt, pc, pmask,
                                             device=self.device, start_x=x0,
                                             start_t=st, seed=seed)
        rmsd = float(np.sqrt(((coords - lig_example.ligand_coords) ** 2).sum(axis=1).mean()))
        return coords, type_idx, rmsd

    # ---- checkpointing (M12: persist GPU runs) ----

    def save(self, path):
        """Serialize config, model weights and the fitted size prior to one file."""
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "cfg": asdict(self.cfg),
            "model_state": self.model.state_dict(),
            "size_prior": asdict(self.size_prior) if self.size_prior is not None else None,
        }, path)

    @classmethod
    def load(cls, path, *, device: str | None = None):
        """Rebuild a Generator from a checkpoint. ``device`` overrides the saved
        one (e.g. load a GPU-trained model on CPU for evaluation)."""
        from esp_dti.dti_gen.size_prior import SizePrior
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = GenConfig(**ckpt["cfg"])
        if device is not None:
            cfg.device = device
        gen = cls(cfg)
        gen.model.load_state_dict(ckpt["model_state"])
        gen.model.to(gen.device)
        if ckpt.get("size_prior") is not None:
            gen.size_prior = SizePrior(**ckpt["size_prior"])
        return gen
