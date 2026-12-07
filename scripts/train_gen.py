"""M12-C: data-scale, GPU-ready training + held-out evaluation of the bond generator.

Trains the joint atom+coord+bond diffusion model on a cached dataset of many
real complexes (``scripts/fetch_complexes.py`` → ``dataset.build_dataset``) and
evaluates it on a **scaffold-cold held-out test split** — so the connectivity
numbers measure generalization, not memorization. This is the instrument for the
open question from M11: does more training data make de-novo samples form
connected molecules?

GPU-ready: ``--device auto`` uses CUDA (or Apple MPS) when present and falls back
to CPU, through the project's central device resolver. Checkpoints let a long GPU
run be saved and resumed.

    # on a GPU box, after fetching a few hundred complexes:
    python -I scripts/train_gen.py --raw-dir data/m12/raw --manifest data/m12/manifest.txt \
        --device auto --epochs 800 --batch-size 16 --timesteps 500 \
        --checkpoint ckpt/m12.pt --out docs/experiments/m12-runs/run.json

Reads untrusted PDB/SDF only as data; run with ``python -I``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from esp_dti.common.device import describe_compute
from esp_dti.dti_gen.bonds import decode_with_bonds
from esp_dti.dti_gen.dataset import (
    audit_split,
    build_dataset,
    dataset_stats,
    load_dataset,
    scaffold_split,
)
from esp_dti.dti_gen.generate import GenConfig, Generator


def _valid(mol, flags):
    return mol is not None and not any("sanitize_failed" in f or "no_valid_atoms" in f
                                       for f in flags)


def eval_roundtrip(examples):
    """Representation check: decode ground-truth (types,coords,bonds) of each test
    ligand and confirm it sanitizes to the correct constitution."""
    from rdkit import Chem
    san = match = 0
    for ex in examples:
        mol, flags = decode_with_bonds(ex.ligand_types, ex.ligand_coords, ex.bond_types)
        if _valid(mol, flags):
            san += 1
            ref = (Chem.MolToSmiles(Chem.MolFromSmiles(ex.smiles), isomericSmiles=False)
                   if ex.smiles else None)
            got = Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(mol)),
                                   isomericSmiles=False)
            if ref and got == ref:
                match += 1
    n = len(examples)
    return {"n": n, "sanitize": san, "match": match,
            "sanitize_rate": round(san / n, 4) if n else 0.0,
            "match_rate": round(match / n, 4) if n else 0.0}


def eval_denovo(gen, examples, k, seed):
    """De-novo generalization: sample k molecules per held-out pocket; measure how
    many are RDKit-valid and how many form a single connected molecule."""
    valid = connected = n = 0
    fracs = []
    for ex in examples:
        for s in range(k):
            coords, types, bmat = gen.sample_bonds(ex, use_size_prior=True, seed=seed + s)
            mol, flags = decode_with_bonds(types, coords, bmat)
            n += 1
            if _valid(mol, flags):
                valid += 1
                fracs.append(mol.GetNumAtoms() / max(1, len(types)))
                if not any(f.startswith("fragments:") for f in flags):
                    connected += 1
    return {"n": n, "valid": valid, "connected": connected,
            "valid_rate": round(valid / n, 4) if n else 0.0,
            "connected_rate": round(connected / n, 4) if n else 0.0,
            "mean_largest_frag_frac": round(float(np.mean(fracs)), 4) if fracs else 0.0}


def eval_recon_curve(gen, examples, levels, seeds):
    """Reconstruction connectivity-vs-change curve on held-out ligands."""
    rows = []
    for st in levels:
        connected = n = 0
        tchg = []
        for ex in examples:
            if ex.bond_types is None:
                continue
            for s in seeds:
                c, t, bm = gen.reconstruct_bonds(ex, start_t=st, seed=s)
                mol, flags = decode_with_bonds(t, c, bm)
                n += 1
                if _valid(mol, flags) and not any(f.startswith("fragments:") for f in flags):
                    connected += 1
                tchg.append(float((t != ex.ligand_types).mean()))
        rows.append({"start_t": st, "n": n, "connected": connected,
                     "type_change": round(float(np.mean(tchg)), 4) if tchg else 0.0})
    return rows


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", help="prebuilt cache .pkl from dataset.build_dataset")
    src.add_argument("--raw-dir", help="dir with pdb/ and sdf/ (build from --manifest)")
    ap.add_argument("--manifest", help="PDBID:COMP manifest (with --raw-dir)")
    ap.add_argument("--cache", default=None, help="where to write the built cache")
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda|cuda:N|mps")
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--timesteps", type=int, default=500)
    ap.add_argument("--feat-dim", type=int, default=64)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=6, help="de-novo samples per test pocket")
    ap.add_argument("--recon-levels", default="10,14,18,25",
                    help="comma start_t levels for the reconstruction curve")
    ap.add_argument("--checkpoint", default=None, help="save trained model here")
    ap.add_argument("--resume", default=None, help="load model from here and skip training")
    ap.add_argument("--out", default="docs/experiments/m12-runs/run.json")
    args = ap.parse_args()

    # --- dataset ---
    if args.dataset:
        examples = load_dataset(args.dataset)
        build_report = None
        print(f"loaded {len(examples)} examples from {args.dataset}")
    else:
        if not args.manifest:
            ap.error("--raw-dir requires --manifest")
        examples, build_report = build_dataset(args.raw_dir, args.manifest, args.cache)
        print(f"built {len(examples)} examples from {args.manifest}")
    if len(examples) < 4:
        raise SystemExit("need at least 4 examples to split and train")

    stats = dataset_stats(examples)
    split = scaffold_split(examples, val_frac=args.val_frac, test_frac=args.test_frac,
                           seed=args.seed)
    audit = audit_split(examples, split)
    print(f"dataset: {stats['n_examples']} examples, {stats['n_distinct_ligands']} ligands, "
          f"{stats['n_scaffolds']} scaffolds; split train/val/test="
          f"{audit['n_train']}/{audit['n_val']}/{audit['n_test']}; leakage_ok={audit['passed']}")
    if not audit["passed"]:
        raise SystemExit(f"scaffold split leaks: {audit['findings']}")
    train_ex = [examples[i] for i in split.train]
    test_ex = [examples[i] for i in split.test]

    cfg = GenConfig(method="bonds", device=args.device, epochs=args.epochs,
                    batch_size=args.batch_size, timesteps=args.timesteps,
                    feat_dim=args.feat_dim, hidden_dim=args.hidden_dim,
                    n_layers=args.n_layers, lr=args.lr, seed=args.seed)

    # --- train or resume ---
    t0 = time.perf_counter()
    if args.resume:
        gen = Generator.load(args.resume, device=args.device)
        gen.size_prior = gen.size_prior or None
        if gen.size_prior is None:
            from esp_dti.dti_gen.size_prior import SizePrior
            gen.size_prior = SizePrior.fit(train_ex)
        train_hist = None
        print(f"resumed from {args.resume} on device={gen.device}")
    else:
        gen = Generator(cfg)
        print(f"training on device={gen.device}: {len(train_ex)} examples, "
              f"{args.epochs} epochs, batch {args.batch_size}...")
        train_hist = gen.train(train_ex, verbose=True)
        if args.checkpoint:
            gen.save(args.checkpoint)
            print(f"checkpoint -> {args.checkpoint}")
    train_s = time.perf_counter() - t0

    # --- held-out evaluation ---
    print("evaluating on scaffold-cold test split...")
    rt = eval_roundtrip(test_ex)
    dn = eval_denovo(gen, test_ex, args.k, args.seed)
    levels = [int(x) for x in args.recon_levels.split(",") if x.strip()]
    recon = eval_recon_curve(gen, test_ex, levels, seeds=list(range(200, 204)))

    result = {
        "compute": describe_compute(),
        "config": {k: getattr(cfg, k) for k in ("method", "device", "epochs",
                   "batch_size", "timesteps", "feat_dim", "hidden_dim", "n_layers",
                   "lr", "seed")},
        "resolved_device": gen.device,
        "dataset": stats, "split_audit": audit,
        "train_seconds": round(train_s, 1),
        "train_history_tail": (train_hist[-1] if train_hist else None),
        "test_roundtrip": rt, "test_denovo": dn, "test_reconstruction_curve": recon,
        "build_report": build_report,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str))

    print("\n=== M12 HELD-OUT SUMMARY ===")
    print(f"device: {gen.device}  |  train {len(train_ex)} / test {len(test_ex)} "
          f"(scaffold-cold, leakage_ok={audit['passed']})")
    print(f"round-trip (representation): sanitize {rt['sanitize']}/{rt['n']} "
          f"match {rt['match']}/{rt['n']}")
    print(f"de-novo (generalization): valid {dn['valid_rate']} "
          f"connected {dn['connected']}/{dn['n']} "
          f"(largest_frag_frac {dn['mean_largest_frag_frac']})")
    best = max(recon, key=lambda r: r["connected"]) if recon else None
    if best:
        print(f"reconstruction: best connected {best['connected']}/{best['n']} at "
              f"start_t={best['start_t']} (type_change {best['type_change']})")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
