"""BG-gate: pocket-conditioned autoregressive molecular GRAPH generation (MGM).

The M11/M12 coordinate-diffusion generator emits a diffuse point cloud, so de-novo
samples fragment (0/102 connected on a held-out scaffold-cold split). This module
takes the master-prompt pivot: generate the molecular **graph** first — connected
and valence-valid *by construction* — and only then place it in 3D. Connectivity is
no longer hoped for from geometry; it is guaranteed by how the graph is built.

How it is guaranteed:
  * atoms are generated in a **BFS order** over the real bond graph, so every atom
    after the root has at least one bond to an already-placed atom (its BFS parent);
  * at generation time, if the model would leave a new atom unbonded, a single bond
    to the most-likely valence-capable existing atom is forced — so the graph is
    always a single connected component;
  * every candidate bond is **valence-masked** against ``MAX_VALENCE`` for both
    endpoints, so the graph stays chemically assemblable.

Bonds are modelled in **Kekulé** form (single/double/triple), matching the M11 bond
representation; RDKit perceives aromaticity on decode. Nothing here is CUDA-specific;
the model runs through the central device resolver and is reproducible on CPU.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from esp_dti.common.device import resolve_device
from esp_dti.common.seeding import seed_everything
from esp_dti.dti_gen.bonds import N_BOND_TYPES
from esp_dti.dti_gen.represent import (
    LIGAND_ELEMENTS,
    MAX_VALENCE,
    N_POCKET_TYPES,
)

# Generatable elements exclude the UNK slot (index 0 of LIGAND_ELEMENTS).
GEN_ELEMENTS = LIGAND_ELEMENTS[1:]            # C, N, O, S, F, P, CL, BR, I, B
N_GEN = len(GEN_ELEMENTS)                     # 10
STOP = N_GEN                                  # element head has N_GEN + 1 classes
# valence a bond order contributes to an atom (Kekulé; aromatic treated as ~1.5→2)
_BOND_VALENCE = {0: 0, 1: 1, 2: 2, 3: 3, 4: 2}


def _gen_to_lig_idx(g: int) -> int:
    """Index into GEN_ELEMENTS → index into LIGAND_ELEMENTS (UNK-offset)."""
    return g + 1


def _max_valence_gen(g: int) -> int:
    return MAX_VALENCE.get(GEN_ELEMENTS[g], 4)


def bfs_order(bond_matrix: np.ndarray, root: int = 0) -> list[int]:
    """BFS node order over the largest connected component containing a real atom.

    A BFS order guarantees every non-root node has an earlier neighbour, which is
    what makes connected-by-construction generation possible. If ``root`` is in a
    small component, the largest component is used instead so training targets come
    from the main molecule."""
    n = bond_matrix.shape[0]
    adj = [np.nonzero(bond_matrix[i] > 0)[0].tolist() for i in range(n)]

    def component(start):
        seen, order, q = {start}, [], deque([start])
        while q:
            u = q.popleft()
            order.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        return order

    seen_all, comps = set(), []
    for s in range(n):
        if s not in seen_all:
            c = component(s)
            comps.append(c)
            seen_all.update(c)
    if not comps:
        return []
    comps.sort(key=len, reverse=True)
    # prefer the component holding `root` only if it is the largest; else the largest
    return comps[0]


@dataclass
class GraphGenConfig:
    d_model: int = 64
    n_gnn_layers: int = 2
    lr: float = 1e-3
    epochs: int = 300
    max_atoms: int = 64
    seed: int = 0
    device: str = "cpu"


class _PocketEncoder(nn.Module):
    """Permutation- and rotation-invariant pocket embedding: per-atom
    [type-embed || distance-to-centroid] → MLP → mean pool."""

    def __init__(self, d: int):
        super().__init__()
        self.type_emb = nn.Embedding(N_POCKET_TYPES, d)
        self.mlp = nn.Sequential(nn.Linear(d + 1, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, ptypes: torch.Tensor, pcoords: torch.Tensor) -> torch.Tensor:
        # ptypes (M,), pcoords (M,3) already pocket-centered
        r = pcoords.norm(dim=-1, keepdim=True)                     # (M,1) invariant
        h = self.mlp(torch.cat([self.type_emb(ptypes), r], dim=-1))
        return h.mean(dim=0)                                        # (d,)


class _GraphEncoder(nn.Module):
    """Small bond-typed message-passing encoder over the partial molecule."""

    def __init__(self, d: int, n_layers: int):
        super().__init__()
        self.elem_emb = nn.Embedding(N_GEN, d)
        self.bond_emb = nn.Embedding(N_BOND_TYPES, d)
        self.msg = nn.ModuleList(
            [nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
             for _ in range(n_layers)])
        self.empty = nn.Parameter(torch.zeros(d))                  # empty-graph token

    def forward(self, elems: list[int], bonds: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """elems: list of GEN-element indices; bonds: (k,k) int bond-type matrix.
        Returns node embeddings (k,d) and graph embedding (d,)."""
        k = len(elems)
        dev = self.empty.device                                    # all tensors on one device
        if k == 0:
            return torch.zeros(0, self.empty.numel(), device=dev), self.empty
        h = self.elem_emb(torch.tensor(elems, device=dev))         # (k,d)
        if k > 1:
            bt = torch.tensor(bonds, device=dev, dtype=torch.long)  # (k,k)
            be = self.bond_emb(bt)                                   # (k,k,d)
            adj = (bt > 0).float().unsqueeze(-1)                     # (k,k,1)
            for layer in self.msg:
                # message from j to i: [h_j || bond_emb(i,j)], masked by adjacency
                hj = h.unsqueeze(0).expand(k, k, -1)                 # (k,k,d)
                m = layer(torch.cat([hj, be], dim=-1)) * adj         # (k,k,d)
                h = h + m.sum(dim=1)                                 # aggregate
        return h, h.mean(dim=0)


class _GraphGenModel(nn.Module):
    def __init__(self, cfg: GraphGenConfig):
        super().__init__()
        d = cfg.d_model
        self.pocket = _PocketEncoder(d)
        self.graph = _GraphEncoder(d, cfg.n_gnn_layers)
        self.elem_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(),
                                       nn.Linear(d, N_GEN + 1))      # + STOP
        self.cand_elem = nn.Embedding(N_GEN, d)                      # proposed new atom
        self.bond_head = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(),
                                       nn.Linear(d, N_BOND_TYPES))

    def elem_logits(self, g_emb, c):
        return self.elem_head(torch.cat([g_emb, c], dim=-1))

    def bond_logits(self, node_h, new_elem, c):
        """node_h (k,d), new_elem int → (k, N_BOND_TYPES) bond-type logits per existing atom."""
        k = node_h.shape[0]
        e = self.cand_elem(torch.tensor([new_elem], device=node_h.device)).expand(k, -1)
        cc = c.unsqueeze(0).expand(k, -1)
        return self.bond_head(torch.cat([node_h, e, cc], dim=-1))


class GraphGenerator:
    """Train / sample / checkpoint a pocket-conditioned graph generator."""

    def __init__(self, cfg: GraphGenConfig | None = None):
        self.cfg = cfg or GraphGenConfig()
        self.device = resolve_device(self.cfg.device)
        self.model = _GraphGenModel(self.cfg).to(self.device)

    # ---- teacher-forcing targets from a real ligand ----

    @staticmethod
    def _targets(example):
        """BFS order + per-step (element, bonds-to-previous) targets for one ligand."""
        bm = np.asarray(example.bond_types)
        lig = np.asarray(example.ligand_types)              # LIGAND_ELEMENTS indices
        order = bfs_order(bm)
        # map to GEN indices (skip any UNK atom, which cannot be generated)
        order = [i for i in order if int(lig[i]) >= 1]
        gen_elems = [int(lig[i]) - 1 for i in order]        # GEN indices
        steps = []
        for k, _node in enumerate(order):
            prev = order[:k]
            bonds_to_prev = [int(bm[_node, p]) for p in prev]
            steps.append((gen_elems[k], bonds_to_prev))
        return order, gen_elems, steps

    def _loss_for_example(self, example):
        c = self.model.pocket(
            torch.tensor(example.pocket_types, device=self.device),
            torch.tensor(example.pocket_coords, device=self.device).float())
        _order, gen_elems, steps = self._targets(example)
        if not gen_elems:
            return None
        losses = []
        built: list[int] = []
        built_bonds = np.zeros((0, 0), dtype=np.int64)
        for k, (elem, bonds_to_prev) in enumerate(steps):
            node_h, g = self.model.graph(built, built_bonds)
            # element choice at this step (STOP is only the final target)
            losses.append(F.cross_entropy(
                self.model.elem_logits(g, c).unsqueeze(0),
                torch.tensor([elem], device=self.device)))
            if k > 0:
                bl = self.model.bond_logits(node_h, elem, c)         # (k, B)
                losses.append(F.cross_entropy(
                    bl, torch.tensor(bonds_to_prev, device=self.device)))
            # extend the built graph with the (teacher-forced) real atom + bonds
            kk = len(built)
            nb = np.zeros((kk + 1, kk + 1), dtype=np.int64)
            nb[:kk, :kk] = built_bonds
            for p, b in enumerate(bonds_to_prev):
                nb[kk, p] = nb[p, kk] = b
            built.append(elem)
            built_bonds = nb
        # final STOP target
        _nh, g = self.model.graph(built, built_bonds)
        losses.append(F.cross_entropy(self.model.elem_logits(g, c).unsqueeze(0),
                                      torch.tensor([STOP], device=self.device)))
        return torch.stack(losses).mean()

    def train(self, examples, *, verbose: bool = False):
        seed_everything(self.cfg.seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr)
        rng = np.random.default_rng(self.cfg.seed)
        history = []
        for epoch in range(self.cfg.epochs):
            self.model.train()
            order = rng.permutation(len(examples))
            tot, nb = 0.0, 0
            for i in order:
                loss = self._loss_for_example(examples[i])
                if loss is None:
                    continue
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

    # ---- sampling: connected + valence-valid by construction ----

    @torch.no_grad()
    def sample(self, example, *, seed=None, max_atoms=None, greedy=False,
               extra_cond=None):
        """Generate (type_idx (n,) into LIGAND_ELEMENTS, bond_matrix (n,n)).
        Connected by construction; empty molecules are returned as-is (n=0).

        ``extra_cond`` (optional, shape (d_model,)) is added to the pocket
        conditioning vector before every element/bond decision. It is the hook by
        which an external conditioner (e.g. the multimodal BLIP stack) actually
        reaches generation — so its effect is non-inert and testable. When ``None``
        (the default) the conditioning is exactly the pocket-only path, bit-for-bit,
        so the proven baseline is preserved."""
        self.model.eval()
        max_atoms = max_atoms or self.cfg.max_atoms
        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(int(seed))
        c = self.model.pocket(
            torch.tensor(example.pocket_types, device=self.device),
            torch.tensor(example.pocket_coords, device=self.device).float())
        if extra_cond is not None:
            c = c + extra_cond.to(device=c.device, dtype=c.dtype)

        def pick(logits):
            if greedy:
                return int(logits.argmax())
            p = F.softmax(logits, dim=-1)
            return int(torch.multinomial(p, 1, generator=gen).item())

        elems: list[int] = []
        bonds = np.zeros((0, 0), dtype=np.int64)
        valence = []                                         # current valence per atom

        while len(elems) < max_atoms:
            node_h, gemb = self.model.graph(elems, bonds)
            el = pick(self.model.elem_logits(gemb, c))
            if el == STOP:
                break
            if len(elems) == 0:
                elems = [el]
                bonds = np.zeros((1, 1), dtype=np.int64)
                valence = [0]
                continue
            # choose a bond order to each existing atom, valence-masked
            bl = self.model.bond_logits(node_h, el, c)        # (k, B)
            k = len(elems)
            new_cap = _max_valence_gen(el)
            chosen = np.zeros(k, dtype=np.int64)
            new_val = 0
            order_by_conf = torch.argsort(bl.max(dim=-1).values, descending=True).tolist()
            for i in order_by_conf:
                cap_i = _max_valence_gen(elems[i]) - valence[i]
                logits_i = bl[i].clone()
                for b in range(N_BOND_TYPES):
                    if _BOND_VALENCE[b] > cap_i or new_val + _BOND_VALENCE[b] > new_cap:
                        logits_i[b] = -1e9
                b = pick(logits_i)
                if b > 0:
                    chosen[i] = b
                    new_val += _BOND_VALENCE[b]
                    valence[i] += _BOND_VALENCE[b]
            # connectivity guarantee: if unbonded, force one bond to a capable atom
            if chosen.sum() == 0:
                cands = [i for i in range(k)
                         if _max_valence_gen(elems[i]) - valence[i] >= 1 and new_cap >= 1]
                if not cands:
                    break                                     # cannot attach → stop
                i = max(cands, key=lambda i: float(bl[i, 1]))
                chosen[i] = 1
                valence[i] += 1
                new_val += 1
            # commit atom
            kk = len(elems)
            nb = np.zeros((kk + 1, kk + 1), dtype=np.int64)
            nb[:kk, :kk] = bonds
            for i in range(kk):
                nb[kk, i] = nb[i, kk] = chosen[i]
            bonds = nb
            elems.append(el)
            valence.append(new_val)

        type_idx = np.array([_gen_to_lig_idx(e) for e in elems], dtype=np.int64)
        return type_idx, bonds

    @torch.no_grad()
    def sample_constrained(self, example, *, seed=None, max_atoms=None, greedy=False,
                           max_tries=8, extra_cond=None):
        """Opt-in strain-constrained sampling (C2/BG7): draw graphs and reject any
        with a strained/exotic motif (``chem_filters``), returning the first clean
        one within ``max_tries`` (else the last draw). The unconstrained :meth:`sample`
        is unchanged, so the BG-gate baseline is preserved; this only trades a little
        coverage for fewer implausible outputs. Returns ``(type_idx, bond_matrix)``."""
        from esp_dti.dti_gen.bonds import decode_with_bonds
        from esp_dti.dti_gen.chem_filters import has_exotic

        base = 0 if seed is None else int(seed)
        last = None
        for t in range(max_tries):
            type_idx, bonds = self.sample(example, seed=base + t * 100003,
                                          max_atoms=max_atoms, greedy=greedy,
                                          extra_cond=extra_cond)
            last = (type_idx, bonds)
            if len(type_idx) == 0:
                continue
            mol, flags = decode_with_bonds(
                type_idx, np.zeros((len(type_idx), 3)), bonds,
                sanitize=True, valence_aware=False, largest_fragment=True)
            bad = mol is None or any(f.startswith("sanitize_failed")
                                     or f == "no_valid_atoms" for f in flags)
            if not bad and not has_exotic(mol):
                return type_idx, bonds
        return last

    @torch.no_grad()
    def sample_3d(self, example, *, seed=None, max_atoms=None, greedy=False,
                  optimize=True, place_in_pocket=True, method="etkdg", placer=None,
                  extra_cond=None):
        """Graph-first end-to-end: sample a connected graph, then put it in 3D.

        The master-prompt pivot is "generate the graph first, THEN condition 3D on
        it". The graph comes from :meth:`sample` (connected + valence-valid by
        construction). Two ways to realise the 3D coordinates:

        * ``method="etkdg"`` (default): RDKit's distance-geometry embedder (ETKDGv3)
          + MMFF/UFF, then the conformer is rigidly centred on the pocket centroid.
          A validated classical method that respects bond geometry by construction;
          the result is a 3D conformer **placed** in the pocket, NOT a docked or
          learned binding pose.
        * ``method="learned"`` (pass a trained ``placer``, a
          :class:`esp_dti.dti_gen.graph3d.Graph3DPlacer`): a learned,
          pocket-conditioned coordinate model generates the coordinates for the fixed
          graph. This is the BG6 learned 3D path; it is still placement, not docking
          (no binding-affinity claim), and at small data scale it is not a convergence
          run — see ``docs/experiments/graph3d-report.md``.

        ``flags`` records exactly what was done; 3D failures are reported with an
        explicit flag, never silently dropped. Returns ``(mol_or_None, flags)``.
        """
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.Geometry import Point3D

        from esp_dti.dti_gen.bonds import decode_with_bonds

        type_idx, bm = self.sample(example, seed=seed, max_atoms=max_atoms,
                                   greedy=greedy, extra_cond=extra_cond)
        mol, flags = decode_with_bonds(
            type_idx, np.zeros((len(type_idx), 3)), bm,
            sanitize=True, valence_aware=False, largest_fragment=True)
        if mol is None or any(f.startswith("sanitize_failed") or f == "no_valid_atoms"
                              for f in flags):
            return None, [*flags, "graph_invalid_no_3d"]

        if method == "learned":
            if placer is None:
                raise ValueError("method='learned' requires a trained Graph3DPlacer")
            # The graph is connected by construction (single fragment), so decode
            # keeps every atom in type_idx order → learned coords align 1:1.
            if mol.GetNumAtoms() != len(type_idx):
                return mol, [*flags, "atom_count_mismatch_no_learned_3d"]
            coords = placer.place(example, type_idx, bm, seed=seed)
            conf = Chem.Conformer(mol.GetNumAtoms())
            for i in range(mol.GetNumAtoms()):
                conf.SetAtomPosition(i, Point3D(*(float(v) for v in coords[i])))
            mol.RemoveAllConformers()
            mol.AddConformer(conf, assignId=True)
            return mol, [*flags, "learned_3d", "placed_in_pocket_frame"]

        molh = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed) if seed is not None else 0xC0FFEE
        if AllChem.EmbedMolecule(molh, params) != 0:
            # retry with random coords, the documented ETKDG fallback
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(molh, params) != 0:
                return mol, [*flags, "etkdg_embed_failed_2d_only"]
        flags.append("etkdg_3d")
        if optimize:
            if AllChem.MMFFHasAllMoleculeParams(molh) and \
                    AllChem.MMFFOptimizeMolecule(molh) == 0:
                flags.append("mmff_optimized")
            elif AllChem.UFFOptimizeMolecule(molh) == 0:
                flags.append("uff_optimized")
        mol3d = Chem.RemoveHs(molh)

        if place_in_pocket:
            # rigid translation only: centre the conformer on the pocket centroid.
            # This is placement, not docking — stated in the docstring and flags.
            pc = np.asarray(example.pocket_coords, dtype=float)
            target = pc.mean(axis=0) if len(pc) else np.zeros(3)
            conf = mol3d.GetConformer()
            xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                             conf.GetAtomPosition(i).z]
                            for i in range(mol3d.GetNumAtoms())])
            xyz = xyz - xyz.mean(axis=0) + target
            for i in range(mol3d.GetNumAtoms()):
                conf.SetAtomPosition(i, Point3D(*(float(v) for v in xyz[i])))
            flags.append("centred_on_pocket_centroid")
        return mol3d, flags

    # ---- checkpointing ----

    def save(self, path):
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": asdict(self.cfg), "model_state": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path, *, device=None):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = GraphGenConfig(**ckpt["cfg"])
        if device is not None:
            cfg.device = device
        gen = cls(cfg)
        gen.model.load_state_dict(ckpt["model_state"])
        gen.model.to(gen.device)
        return gen
