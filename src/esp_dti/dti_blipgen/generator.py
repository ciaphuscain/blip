"""C5 / BG12 integration tie.

Wires the multimodal BLIP conditioning stack (BG1-BG4) onto the proven graph-first
``GraphGenerator``. The DEFAULT path is unchanged and pocket-only: ``BlipGenerator`` with
``multimodal=False`` delegates to ``GraphGenerator`` bit-for-bit (the ``extra_cond`` hook
is ``None``). The multimodal path is OPT-IN: it builds a single conditioning vector from
the protein (pocket structure tokens, and optionally ESM residue tokens), fuses them, and
ADDS the projected result to the generator's pocket conditioning via ``extra_cond`` — so
the alignment the C4 heads learn actually reaches generation (non-inert).

Honesty line: enabling the multimodal path changes generation (tested), but whether it
*improves* generation quality needs a GPU convergence run with Tier 2/3 data and is NOT
claimed here. On CPU at n=52 this is plumbing + correctness, labelled "not a convergence
run". The conditioner's parameters are untrained unless you train them; an untrained
conditioner simply perturbs conditioning — it does not add signal."""

from __future__ import annotations

import torch
from torch import nn

from esp_dti.dti_blipgen.encoders import ProtStructEncoder
from esp_dti.dti_blipgen.fusion import FusionTransformer

_MOD_RESIDUE = 0
_MOD_POCKET = 1


class MultiModalConditioner(nn.Module):
    """Protein (pocket structure [+ optional ESM residues]) -> one conditioning vector.

    Returns a vector of size ``d_cond`` (the ``GraphGenerator`` pocket-embedding dim),
    ready to be passed as ``extra_cond``. E(3)-invariant in the pocket coordinates
    (the pocket encoder uses pairwise distances only), so adding it as conditioning
    cannot break the coordinate net's equivariance."""

    def __init__(self, d_model: int = 64, d_cond: int = 64, residue_dim: int | None = None,
                 n_prot_layers: int = 2, n_fusion_layers: int = 2):
        super().__init__()
        self.prot_enc = ProtStructEncoder(d_model=d_model, n_layers=n_prot_layers)
        self.fusion = FusionTransformer(d_model=d_model, n_layers=n_fusion_layers,
                                        dropout=0.0)
        self.res_proj = nn.Linear(residue_dim, d_model) if residue_dim else None
        self.out = nn.Linear(d_model, d_cond)

    def forward(self, example, residue_emb: torch.Tensor | None = None) -> torch.Tensor:
        dev = self.out.weight.device
        ptypes = torch.as_tensor(example.pocket_types, device=dev)
        pcoords = torch.as_tensor(example.pocket_coords, device=dev).float()
        pocket_tok = self.prot_enc(ptypes, pcoords)             # (M, d)
        toks = [pocket_tok]
        mods = [torch.full((pocket_tok.shape[0],), _MOD_POCKET, dtype=torch.long, device=dev)]
        if residue_emb is not None:
            if self.res_proj is None:
                raise ValueError("residue_emb supplied but conditioner built without "
                                 "residue_dim; set residue_dim to the ESM width")
            r = self.res_proj(torch.as_tensor(residue_emb, device=dev).float())
            toks.append(r)
            mods.append(torch.full((r.shape[0],), _MOD_RESIDUE, dtype=torch.long, device=dev))
        tokens = torch.cat(toks, dim=0).unsqueeze(0)            # (1, T, d)
        modality = torch.cat(mods, dim=0).unsqueeze(0)          # (1, T)
        _fused, pooled = self.fusion(tokens, modality)          # pooled (1, d)
        return self.out(pooled.squeeze(0))                      # (d_cond,)


class BlipGenerator:
    """Orchestrator: default pocket-only graph generation, opt-in multimodal conditioning.

    ``gg`` is a trained (or smoke-trained) ``GraphGenerator``; ``conditioner`` is an
    optional ``MultiModalConditioner`` whose ``d_cond`` must match ``gg``'s ``d_model``."""

    def __init__(self, gg, conditioner: MultiModalConditioner | None = None):
        self.gg = gg
        self.conditioner = conditioner

    def _extra_cond(self, example, multimodal, residue_emb):
        if not multimodal:
            return None
        if self.conditioner is None:
            raise ValueError("multimodal=True requires a MultiModalConditioner")
        with torch.no_grad():
            return self.conditioner(example, residue_emb=residue_emb)

    def conditioning(self, example, *, residue_emb=None) -> torch.Tensor:
        """Expose the conditioning vector the multimodal path would inject."""
        if self.conditioner is None:
            raise ValueError("no conditioner configured")
        with torch.no_grad():
            return self.conditioner(example, residue_emb=residue_emb)

    def sample(self, example, *, seed=None, max_atoms=None, greedy=False,
               multimodal=False, residue_emb=None):
        extra = self._extra_cond(example, multimodal, residue_emb)
        return self.gg.sample(example, seed=seed, max_atoms=max_atoms, greedy=greedy,
                              extra_cond=extra)

    def sample_3d(self, example, *, seed=None, max_atoms=None, greedy=False,
                  method="etkdg", placer=None, multimodal=False, residue_emb=None,
                  **kw):
        extra = self._extra_cond(example, multimodal, residue_emb)
        return self.gg.sample_3d(example, seed=seed, max_atoms=max_atoms, greedy=greedy,
                                 method=method, placer=placer, extra_cond=extra, **kw)
