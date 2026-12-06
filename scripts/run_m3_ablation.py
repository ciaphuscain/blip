"""M3-D: component ablation under a LEAKAGE-CONTROLLED cold split.

The reference joint-cold split leaks drugs (string-identity partitioning; see
scripts/audit_reference_splits.py), so component comparisons on it would be
confounded. Here we pool the reference human pairs, standardize + dedup (M1),
build an M1 drug-cluster-cold split (certified clean by the auditor), extract
ESM-2 features once, and run an additive component ladder across seeds.

Ladder (each step adds one component on top of the previous):
  C1 plain-mlp     : classifier only
  C2 +curriculum   : + Progressive Sample Selection
  C3 +clip(ITC)    : + symmetric InfoNCE alignment      (= M2 full baseline)
  C4 +cross-attn   : + BLIP cross-attention fusion
  C5 +itm          : + BLIP hard-negative matching loss (= full ESP-DTI-BLIP)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from esp_dti.datasets.leakage import audit_split
from esp_dti.datasets.splits import cluster_cold_split
from esp_dti.datasets.standardize_dataset import standardize_dataset
from esp_dti.dti_blip.data import (
    arrays_from_standardized,
    build_datasets,
    load_reference_split,
)
from esp_dti.dti_blip.experiment import ExperimentConfig, run_sweep


def pooled_human_df(data_root: Path) -> pd.DataFrame:
    frames = []
    for sub in ("train", "valid", "test"):
        sa = load_reference_split(data_root / sub)
        frames.append(pd.DataFrame({"SMILES": sa.smiles, "Protein": sa.sequence, "Y": sa.label}))
    raw = pd.concat(frames, ignore_index=True)
    std, _ = standardize_dataset(raw, dataset_name="human-pooled", deduplicate_pairs=True)
    return std


def ladder(epochs: int, seeds: tuple, device: str):
    base = {"epochs": epochs, "seeds": seeds, "device": device, "batch_size": 64}
    return [
        ExperimentConfig(name="C1_plain_mlp", model_type="baseline",
                         use_clip=False, use_curriculum=False, **base),
        ExperimentConfig(name="C2_curriculum", model_type="baseline",
                         use_clip=False, use_curriculum=True, **base),
        ExperimentConfig(name="C3_clip_itc", model_type="baseline",
                         use_clip=True, use_curriculum=True, **base),
        ExperimentConfig(name="C4_cross_attn", model_type="blip",
                         use_clip=True, use_cross_attention=True, use_curriculum=True, **base),
        ExperimentConfig(name="C5_itm", model_type="blip",
                         use_clip=True, use_cross_attention=True, use_itm=True,
                         use_curriculum=True, **base),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--protein-backend", choices=["simple", "esm"], default="esm")
    ap.add_argument("--esm-model", default="esm2_t6_8M_UR50D")
    ap.add_argument("--feature-dim", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--mc-passes", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="docs/experiments/m3-runs/ablation.json")
    args = ap.parse_args()

    std = pooled_human_df(Path(args.data_root))
    split = cluster_cold_split(std, entity="drug", drug_threshold=0.9, seed=42)
    report = audit_split(std, split, dataset="human-drug-cluster-cold")
    print(f"clean-split audit passed={report.passed} | "
          f"train={len(split['train'])} val={len(split['val'])} test={len(split['test'])}")
    if not report.passed:
        for f in report.critical:
            print(f"  CRITICAL {f['check']}: {f['count']}")
        raise SystemExit("refusing to run ablation on a split with CRITICAL leakage")

    train = arrays_from_standardized(std, split["train"])
    val = arrays_from_standardized(std, split["val"])
    test = arrays_from_standardized(std, split["test"])
    print(f"pos rates: train={train.label.mean():.3f} test={test.label.mean():.3f}")

    datasets, _ = build_datasets(train, val, test, feature_dim=args.feature_dim,
                                 protein_backend=args.protein_backend, esm_model=args.esm_model)

    results = {"split": "human-drug-cluster-cold", "audit_passed": report.passed,
               "backend": args.protein_backend, "feature_dim": args.feature_dim,
               "n_train": len(train.label), "n_test": len(test.label),
               "test_pos_rate": float(test.label.mean()), "configs": []}
    for cfg in ladder(args.epochs, tuple(args.seeds), args.device):
        print(f"\n=== {cfg.name} ===")
        sweep = run_sweep(datasets, args.feature_dim, cfg,
                          calibrate=True, mc_passes=args.mc_passes, verbose=False)
        agg = sweep["aggregate"]
        results["configs"].append({"name": cfg.name, "aggregate": agg,
                                    "per_seed": sweep["per_seed"]})
        au = agg.get("auroc", {})
        ec = agg.get("ece", {})
        print(f"  AUROC {au.get('mean',float('nan')):.4f}+/-{au.get('std',0):.4f} | "
              f"ECE {ec.get('mean',float('nan')):.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
