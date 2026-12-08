"""C1 / BG6: learned graph-conditioned 3D placement.

The BG-gate closed the generate loop to 3D with a *classical* embedder (ETKDG);
this module is the learned alternative the master-prompt pivot calls for: place a
**fixed** molecular graph (known atom types + known bond matrix, e.g. from
``GraphGenerator.sample``) in 3D, conditioned on the pocket. Atom types and the bond
graph are NOT generated here — they are held fixed and only coordinates are produced,
so by construction the 3D output describes exactly the input graph (the graph↔coord
correspondence the BG0 audit requires).

Design. A coordinate-only DDPM over an E(3)-equivariant network built on the same
message-passing math as ``egnn.py`` (M5), with one addition: the known bond type of
each ligand atom pair is injected as a per-edge feature, so the network can learn
"bonded ≈ 1.3–1.6 Å" while all atom pairs still exert distance-based (excluded-volume)
forces. This is a strict superset of the M5 pocket-conditioned denoiser — it does not
modify the shared ``EGNN`` (baselines M5/M6/M11 stay byte-for-byte intact) and reuses
the DDPM schedule/posterior derivation from ``diffusion.py``.

Honesty: at the data scale available in this container (tens of complexes, CPU) this
is not a convergence run; it is a correct, tested, GPU-ready learned placer, reported
head-to-head against the ETKDG baseline. Nothing here is CUDA-specific.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from esp_dti.common.device import resolve_device
from esp_dti.common.seeding import seed_everything
from esp_dti.dti_gen.bonds import N_BOND_TYPES
from esp_dti.dti_gen.diffusion import cosine_beta_schedule
from esp_dti.dti_gen.egnn import build_adjacency
from esp_dti.dti_gen.generate import make_batch
from esp_dti.dti_gen.represent import N_LIGAND_TYPES, N_POCKET_TYPES


class _BondEGNNLayer(nn.Module):
    """E(3)-equivariant message passing with an optional per-edge bond feature.

    Identical coordinate-update algebra to :class:`esp_dti.dti_gen.egnn.EGNNLayer`
    (equivariant: displacement is a scalar times the coordinate difference), with the
    edge MLP additionally reading a bond-type embedding for the pair. Bond edges are
    invariant features, so equivariance is preserved."""

    def __init__(self, feat_dim: int, hidden_dim: int = 64, edge_dim: int = 0,
                 coord_scale: float = 1.0):
        super().__init__()
        self.coord_scale = coord_scale
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * feat_dim + 1 + edge_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(feat_dim + hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, feat_dim),
        )

    def forward(self, h, x, adj, movable, edge_attr=None):
        b, n, _ = h.shape
        hi = h.unsqueeze(2).expand(b, n, n, -1)
        hj = h.unsqueeze(1).expand(b, n, n, -1)
        diff = x.unsqueeze(2) - x.unsqueeze(1)                 # (B,N,N,3)
        dist2 = (diff ** 2).sum(-1, keepdim=True)             # (B,N,N,1)

        parts = [hi, hj, dist2]
        if edge_attr is not None:
            parts.append(edge_attr)
        m = self.edge_mlp(torch.cat(parts, dim=-1))           # (B,N,N,H)
        a = adj.unsqueeze(-1).to(m.dtype)
        m = m * a

        coord_w = self.coord_mlp(m) * a                       # (B,N,N,1)
        denom = dist2 + 1.0
        dx = (diff / denom * coord_w).sum(dim=2)              # (B,N,3)
        dx = dx * movable.unsqueeze(-1).to(dx.dtype)
        x = x + self.coord_scale * dx

        agg = m.sum(dim=2)
        h = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        return h, x


class GraphCond3DDenoiser(nn.Module):
    """Predict coordinate noise for a ligand whose atom types and bonds are fixed."""

    def __init__(self, feat_dim: int = 64, hidden_dim: int = 64, n_layers: int = 4,
                 edge_dim: int = 16, use_parity: bool = False):
        super().__init__()
        self.feat_dim = feat_dim
        self.use_parity = use_parity
        self.lig_in = nn.Linear(N_LIGAND_TYPES, feat_dim)      # known types (clamped)
        self.pocket_emb = nn.Embedding(N_POCKET_TYPES, feat_dim)
        self.is_pocket = nn.Parameter(torch.zeros(1, 1, feat_dim))
        self.bond_emb = nn.Embedding(N_BOND_TYPES, edge_dim)   # 0 == "none"
        self.edge_dim = edge_dim
        # opt-in parity channel (C2/BG7): projects the per-node signed-volume
        # pseudoscalar so the net can represent chirality, which the pure-distance
        # EGNN cannot. Default off → baseline stays reflection-invariant.
        self.parity_in = nn.Linear(1, feat_dim) if use_parity else None
        self.time_mlp = nn.Sequential(nn.Linear(1, feat_dim), nn.SiLU(),
                                      nn.Linear(feat_dim, feat_dim))
        self.layers = nn.ModuleList(
            [_BondEGNNLayer(feat_dim, hidden_dim, edge_dim) for _ in range(n_layers)])

    def forward(self, z_x, lig_types_onehot, bond_idx, lig_mask,
                pocket_types, pocket_coords, pocket_mask, t_frac):
        """z_x (B,Nl,3) noisy coords; lig_types_onehot (B,Nl,T) known types;
        bond_idx (B,Nl,Nl) int known bond types. Returns eps_x (B,Nl,3)."""
        b, nl, _ = z_x.shape
        mp = pocket_coords.size(1)
        te = self.time_mlp(t_frac.view(b, 1, 1).to(z_x.dtype))
        hl = self.lig_in(lig_types_onehot) + te
        if self.parity_in is not None:
            from esp_dti.dti_gen.stereo import parity_node_feature
            pf = parity_node_feature(z_x, bond_idx > 0, lig_mask)  # (B,Nl,1)
            hl = hl + self.parity_in(pf)
        hp = self.pocket_emb(pocket_types) + self.is_pocket + te

        h = torch.cat([hl, hp], dim=1)
        x = torch.cat([z_x, pocket_coords], dim=1)
        node_mask = torch.cat([lig_mask, pocket_mask], dim=1)
        movable = torch.cat([lig_mask, torch.zeros_like(pocket_mask)], dim=1)
        adj = build_adjacency(node_mask)                       # all real pairs

        # bond edge features, placed in the ligand block only; pocket region = none(0)
        n = nl + mp
        full_bond = torch.zeros(b, n, n, dtype=torch.long, device=z_x.device)
        full_bond[:, :nl, :nl] = bond_idx
        edge_attr = self.bond_emb(full_bond)                   # (B,n,n,edge_dim)

        for layer in self.layers:
            h, x = layer(h, x, adj, movable, edge_attr)
        return (x - torch.cat([z_x, pocket_coords], dim=1))[:, :nl, :]


class GraphCond3D(nn.Module):
    """Coordinate-only DDPM (types + bonds fixed). Schedule mirrors PocketDiffusion."""

    def __init__(self, denoiser: GraphCond3DDenoiser, timesteps: int = 500,
                 coord_norm: float = 3.0, coord_clamp: float = 10.0):
        super().__init__()
        self.denoiser = denoiser
        self.T = timesteps
        self.coord_norm = coord_norm
        self.coord_clamp = coord_clamp
        betas = torch.tensor(cosine_beta_schedule(timesteps), dtype=torch.float32)
        acp = torch.cumprod(1.0 - betas, dim=0)
        acp_prev = torch.cat([torch.ones(1), acp[:-1]])
        self.register_buffer("betas", betas)
        self.register_buffer("acp", acp)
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

    def _bond_idx(self, e0):
        """one-hot bond tensor (B,Nl,Nl,B_t) -> int indices (B,Nl,Nl)."""
        return e0.argmax(dim=-1)

    def loss(self, batch):
        x0 = batch["x0"] / self.coord_norm
        lig_mask = batch["lig_mask"]
        b = x0.size(0)
        t = torch.randint(0, self.T, (b,), device=x0.device)
        m3 = lig_mask.unsqueeze(-1).to(x0.dtype)
        zx, eps_x = self._noise(x0, t, m3)
        pred_x = self.denoiser(
            zx, batch["h0"], self._bond_idx(batch["e0"]), lig_mask,
            batch["pocket_types"], batch["pocket_coords"] / self.coord_norm,
            batch["pocket_mask"], t.float() / self.T)
        n = lig_mask.sum().clamp(min=1)
        lx = (((pred_x - eps_x) * m3) ** 2).sum() / (n * 3)
        return lx, {"loss_coord": lx.item()}

    @torch.no_grad()
    def sample(self, lig_types_onehot, bond_idx, pocket_types, pocket_coords,
               pocket_mask, *, device="cpu", seed=None):
        """Place a fixed graph. lig_types_onehot (1,Nl,T), bond_idx (1,Nl,Nl).
        Returns coords (Nl,3)."""
        if seed is not None:
            torch.manual_seed(seed)
        nl = lig_types_onehot.size(1)
        lig_mask = torch.ones(1, nl, dtype=torch.bool, device=device)
        pocket_coords = pocket_coords / self.coord_norm
        zx = torch.randn(1, nl, 3, device=device)
        for i in reversed(range(self.T)):
            t = torch.tensor([i], device=device)
            pred_x = self.denoiser(zx, lig_types_onehot, bond_idx, lig_mask,
                                   pocket_types, pocket_coords, pocket_mask,
                                   t.float() / self.T)
            sa, soma = self.sqrt_acp[i], self.sqrt_one_minus_acp[i]
            x0_x = ((zx - soma * pred_x) / sa).clamp(-self.coord_clamp, self.coord_clamp)
            mean_x = self.post_c0[i] * x0_x + self.post_c1[i] * zx
            if i > 0:
                sigma = torch.sqrt(self.post_var[i])
                zx = mean_x + sigma * torch.randn_like(zx)
            else:
                zx = mean_x
        return (zx[0] * self.coord_norm).cpu().numpy()


@dataclass
class Graph3DConfig:
    pocket_context_k: int = 64
    feat_dim: int = 64
    hidden_dim: int = 64
    n_layers: int = 4
    edge_dim: int = 16
    timesteps: int = 500
    epochs: int = 100
    lr: float = 1e-3
    batch_size: int = 8
    device: str = "cpu"
    seed: int = 42


class Graph3DPlacer:
    """Train / place / checkpoint the learned graph-conditioned 3D model."""

    def __init__(self, cfg: Graph3DConfig | None = None):
        self.cfg = cfg or Graph3DConfig()
        self.device = resolve_device(self.cfg.device)
        denoiser = GraphCond3DDenoiser(self.cfg.feat_dim, self.cfg.hidden_dim,
                                       self.cfg.n_layers, self.cfg.edge_dim)
        self.model = GraphCond3D(denoiser, timesteps=self.cfg.timesteps).to(self.device)

    def train(self, examples, *, verbose: bool = False):
        bonded = [e for e in examples if e.bond_types is not None]
        if not bonded:
            raise ValueError("Graph3DPlacer needs examples with bond_types")
        seed_everything(self.cfg.seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr)
        rng = np.random.default_rng(self.cfg.seed)
        history = []
        for epoch in range(self.cfg.epochs):
            order = rng.permutation(len(bonded))
            self.model.train()
            tot, nb = 0.0, 0
            for s in range(0, len(order), self.cfg.batch_size):
                idx = order[s:s + self.cfg.batch_size]
                batch = make_batch([bonded[i] for i in idx], self.cfg.pocket_context_k,
                                   self.device, with_bonds=True)
                loss, _ = self.model.loss(batch)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
                nb += 1
            rec = {"epoch": epoch, "loss": round(tot / max(nb, 1), 4)}
            history.append(rec)
            if verbose and (epoch % max(1, self.cfg.epochs // 10) == 0
                            or epoch == self.cfg.epochs - 1):
                print(f"  epoch {epoch:4d} loss {rec['loss']:.4f}")
        return history

    @torch.no_grad()
    def place(self, example, type_idx, bond_matrix, *, seed=None):
        """Place a fixed graph (type_idx (n,), bond_matrix (n,n)) in `example`'s
        pocket. Returns coords (n,3) in the pocket-centered frame."""
        self.model.eval()
        n = len(type_idx)
        oh = np.zeros((1, n, N_LIGAND_TYPES), dtype=np.float32)
        oh[0, np.arange(n), np.asarray(type_idx)] = 1.0
        bidx = torch.tensor(np.asarray(bond_matrix)[None], device=self.device).long()
        pc, pt = _nearest_pocket_coords(example, self.cfg.pocket_context_k)
        mp = len(pt)
        return self.model.sample(
            torch.tensor(oh, device=self.device),
            bidx,
            torch.tensor(pt[None], device=self.device).long(),
            torch.tensor(pc[None], device=self.device).float(),
            torch.ones(1, mp, dtype=torch.bool, device=self.device),
            device=self.device, seed=seed)

    def save(self, path):
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": asdict(self.cfg), "model_state": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path, *, device=None):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = Graph3DConfig(**ckpt["cfg"])
        if device is not None:
            cfg.device = device
        placer = cls(cfg)
        placer.model.load_state_dict(ckpt["model_state"])
        placer.model.to(placer.device)
        return placer


def _nearest_pocket_coords(example, k: int):
    lig_centroid = example.ligand_coords.mean(axis=0) if example.n_ligand else \
        example.pocket_coords.mean(axis=0)
    d = np.linalg.norm(example.pocket_coords - lig_centroid, axis=1)
    idx = np.argsort(d)[:k]
    return example.pocket_coords[idx], example.pocket_types[idx]
