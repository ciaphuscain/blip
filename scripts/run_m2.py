"""M2 driver: reproduce the ESP-DTI baseline on a reference dataset split.

CPU-first. Defaults to the offline "simple" protein backend so the smoke run
needs no network; pass --protein-backend esm for a real run (downloads ESM-2
from HuggingFace and caches residue embeddings to disk).

Usage:
  python scripts/run_m2.py --data-root <ref>/human/random --epochs 10
  python scripts/run_m2.py --data-root <ref>/human/random --subset 1000 --epochs 5

The reference index-CSV layout expected under --data-root:
  {train,valid,test}/{samples,smiles,sequence}.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from esp_dti.dti_blip.data import SplitArrays, build_datasets, load_reference_split
from esp_dti.dti_blip.train import TrainConfig, train


def _subset(sa: SplitArrays, n: int, seed: int) -> SplitArrays:
    if n <= 0 or n >= len(sa.label):
        return sa
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(sa.label), size=n, replace=False)
    return SplitArrays(
        smiles=[sa.smiles[i] for i in idx],
        sequence=[sa.sequence[i] for i in idx],
        label=sa.label[idx],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="dir with train/valid/test subfolders")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--feature-dim", type=int, default=1024)
    ap.add_argument("--protein-backend", choices=["simple", "esm"], default="simple")
    ap.add_argument("--esm-model", default="esm2_t6_8M_UR50D")
    ap.add_argument("--subset", type=int, default=0, help="train subset size (0 = all)")
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="docs/experiments/m2-runs/latest")
    args = ap.parse_args()

    root = Path(args.data_root)
    train_sa = _subset(load_reference_split(root / "train"), args.subset, args.seed)
    val_sa = load_reference_split(root / "valid")
    test_sa = load_reference_split(root / "test")

    print(f"loaded: train={len(train_sa.label)} val={len(val_sa.label)} test={len(test_sa.label)}")
    print(f"train pos rate={train_sa.label.mean():.3f} | backend={args.protein_backend}")

    datasets, _ = build_datasets(
        train_sa, val_sa, test_sa,
        feature_dim=args.feature_dim,
        protein_backend=args.protein_backend,
        esm_model=args.esm_model,
    )

    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        use_curriculum=not args.no_curriculum,
        device=args.device,
        seed=args.seed,
    )
    _model, history = train(datasets, input_dim=args.feature_dim, cfg=cfg, out_dir=args.out_dir)

    print("\n=== TEST METRICS ===")
    print(json.dumps(history.get("test", {}), indent=2))
    print(f"\nmanifest: {Path(args.out_dir) / 'run_manifest.json'}")


if __name__ == "__main__":
    main()
