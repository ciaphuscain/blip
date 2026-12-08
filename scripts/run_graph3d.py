"""C1 / BG6 evidence: learned graph-conditioned 3D vs the ETKDG baseline.

Trains the learned placer (`graph3d.Graph3DPlacer`) on the M12 scaffold-cold train
set and, on the held-out test set, places each ligand's OWN fixed graph (types +
bonds) and measures geometry it was never shown: bonded-pair bond lengths (should
concentrate near ~1.3-1.6 A), clash rate, and RMSD to the crystal pose (Kabsch-
aligned). The same ligands are placed by the ETKDG baseline for a head-to-head. This
is placement of a fixed graph, not docking; small-scale, not a convergence run.

Usage:
    python -I scripts/run_graph3d.py --device auto --epochs 400 \
        --out docs/experiments/graph3d-runs/run-cpu.json \
        --ckpt data/graph3d/placer-cpu.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from esp_dti.common.device import describe_compute
from esp_dti.dti_gen.dataset import audit_split, load_dataset, scaffold_split
from esp_dti.dti_gen.graph3d import Graph3DConfig, Graph3DPlacer

RDLogger.DisableLog("rdApp.*")

_BOND_LO, _BOND_HI, _CLASH = 1.1, 1.8, 0.9


def _kabsch_rmsd(a, b):
    """RMSD after optimal rigid alignment of a onto b (both (n,3))."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    h = a.T @ b
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    a_rot = a @ r.T
    return float(np.sqrt(((a_rot - b) ** 2).sum(axis=1).mean()))


def _bond_geometry(coords, bm):
    """Mean bonded / non-bonded distance and clash rate for a pose."""
    n = len(coords)
    d = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    iu = np.triu_indices(n, 1)
    bonded = bm[iu] > 0
    dd = d[iu]
    b = dd[bonded]
    nb = dd[~bonded]
    return {
        "mean_bonded": float(b.mean()) if len(b) else None,
        "mean_nonbonded": float(nb.mean()) if len(nb) else None,
        "frac_bonded_in_range": float(((b >= _BOND_LO) & (b <= _BOND_HI)).mean())
        if len(b) else None,
        "clash_rate": float((nb < _CLASH).mean()) if len(nb) else 0.0,
    }


def _etkdg_coords(type_idx, bm, seed):
    """ETKDG baseline coords for the same fixed graph (or None on failure)."""
    from esp_dti.dti_gen.bonds import decode_with_bonds
    mol, flags = decode_with_bonds(type_idx, np.zeros((len(type_idx), 3)), bm,
                                   sanitize=True, valence_aware=False,
                                   largest_fragment=True)
    if mol is None or any(f.startswith("sanitize_failed") or f == "no_valid_atoms"
                          for f in flags):
        return None
    molh = Chem.AddHs(mol)
    p = AllChem.ETKDGv3()
    p.randomSeed = int(seed)
    if AllChem.EmbedMolecule(molh, p) != 0:
        p.useRandomCoords = True
        if AllChem.EmbedMolecule(molh, p) != 0:
            return None
    AllChem.MMFFOptimizeMolecule(molh)
    mol2 = Chem.RemoveHs(molh)
    if mol2.GetNumAtoms() != len(type_idx):
        return None
    conf = mol2.GetConformer()
    return np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                      conf.GetAtomPosition(i).z] for i in range(mol2.GetNumAtoms())])


def _agg(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(float(np.mean(vals)), 3) if vals else None


def evaluate(placer, test, *, seed0=500):
    learned_rows, etkdg_rows, recon = [], [], []
    for i, ex in enumerate(test):
        if ex.bond_types is None or ex.n_ligand < 2:
            continue
        bm = np.asarray(ex.bond_types)
        lc = placer.place(ex, ex.ligand_types, bm, seed=seed0 + i)
        learned_rows.append(_bond_geometry(lc, bm))
        recon.append({"learned_rmsd": _kabsch_rmsd(lc, ex.ligand_coords)})
        ec = _etkdg_coords(ex.ligand_types, bm, seed0 + i)
        if ec is not None:
            etkdg_rows.append(_bond_geometry(ec, bm))
            recon[-1]["etkdg_rmsd"] = _kabsch_rmsd(ec, ex.ligand_coords)
    return {
        "n_placed": len(learned_rows),
        "learned": {k: _agg(learned_rows, k) for k in
                    ("mean_bonded", "mean_nonbonded", "frac_bonded_in_range", "clash_rate")},
        "etkdg_baseline": {k: _agg(etkdg_rows, k) for k in
                           ("mean_bonded", "mean_nonbonded", "frac_bonded_in_range", "clash_rate")},
        "reconstruction_rmsd_to_crystal": {
            "learned_mean": _agg(recon, "learned_rmsd"),
            "etkdg_mean": _agg(recon, "etkdg_rmsd"),
            "note": "Kabsch-aligned RMSD to the crystal pose; lower is better. "
                    "Neither is docking; both place a FIXED graph.",
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/m12/cache.pkl")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--timesteps", type=int, default=500)
    ap.add_argument("--feat-dim", type=int, default=64)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/experiments/graph3d-runs/run.json")
    ap.add_argument("--ckpt", default="")
    args = ap.parse_args()

    ds = load_dataset(args.cache)
    split = scaffold_split(ds, seed=args.seed)
    report = audit_split(ds, split)
    if not report.get("passed", False):
        raise SystemExit(f"LEAKAGE AUDIT FAILED: {report}")
    train = [ds[i] for i in split.train]
    test = [ds[i] for i in split.test]
    print(f"train={len(train)} test={len(test)} audit=ok")

    cfg = Graph3DConfig(feat_dim=args.feat_dim, hidden_dim=args.hidden_dim,
                        n_layers=args.n_layers, timesteps=args.timesteps,
                        epochs=args.epochs, device=args.device, seed=args.seed)
    placer = Graph3DPlacer(cfg)
    print(f"device={placer.device} training {args.epochs} epochs ...")
    history = placer.train(train, verbose=True)
    metrics = evaluate(placer, test)
    print(json.dumps(metrics, indent=2))

    out = {
        "experiment": "C1/BG6 learned graph-conditioned 3D vs ETKDG",
        "dataset": {"cache": args.cache, "n_train": len(train), "n_test": len(test),
                    "split": "scaffold-cold", "audit": report},
        "config": {"feat_dim": args.feat_dim, "hidden_dim": args.hidden_dim,
                   "n_layers": args.n_layers, "timesteps": args.timesteps,
                   "epochs": args.epochs, "seed": args.seed},
        "compute": describe_compute(),
        "train_final_loss": history[-1]["loss"],
        "not_a_convergence_run": True,
        "metrics": metrics,
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))
    print(f"wrote {outp}")
    if args.ckpt:
        placer.save(args.ckpt)
        print(f"saved checkpoint {args.ckpt}")


if __name__ == "__main__":
    main()
