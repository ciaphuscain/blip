"""BG3: Protein-Molecule Contrastive (PMC) head — wired NON-INERT.

The M3 post-mortem found the contrastive (ITC) objective inert: it trained only the
projection heads + logit_scale, which never fed the classifier, so it could not change
any decision. PMC avoids that by construction: the protein projector it trains is also
the source of the **conditioning vector the generator consumes** (:meth:`condition`).
A contrastive gradient therefore moves a tensor that is downstream of generation — the
acceptance test is exactly that one contrastive step changes the conditioning vector.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class PMCHead(nn.Module):
    def __init__(self, prot_dim: int, mol_dim: int, proj_dim: int = 64,
                 temperature: float = 0.07):
        super().__init__()
        self.proj_prot = nn.Sequential(nn.Linear(prot_dim, proj_dim), nn.SiLU(),
                                        nn.Linear(proj_dim, proj_dim))
        self.proj_mol = nn.Sequential(nn.Linear(mol_dim, proj_dim), nn.SiLU(),
                                      nn.Linear(proj_dim, proj_dim))
        self.logit_scale = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(
            1.0 / temperature)))))

    def embed(self, prot, mol):
        return (F.normalize(self.proj_prot(prot), dim=-1),
                F.normalize(self.proj_mol(mol), dim=-1))

    def forward(self, prot, mol):
        pe, me = self.embed(prot, mol)
        sim = self.logit_scale.exp() * pe @ me.t()
        return {"prot_emb": pe, "mol_emb": me, "similarity": sim}

    def clip_loss(self, similarity):
        b = similarity.size(0)
        if b < 2:
            return similarity.sum() * 0.0
        labels = torch.arange(b, device=similarity.device)
        return 0.5 * (F.cross_entropy(similarity, labels)
                      + F.cross_entropy(similarity.t(), labels))

    def condition(self, prot):
        """The conditioning vector the generator consumes — the SAME trained protein
        projection, so PMC is not inert: its gradient shapes what generation sees."""
        return F.normalize(self.proj_prot(prot), dim=-1)
