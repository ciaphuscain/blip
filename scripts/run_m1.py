"""M1 end-to-end driver: standardize -> split -> leakage-audit -> freeze.

Usage:
    python scripts/run_m1.py --input data/raw/human.csv --name human \
        --out data/processed --splits data/splits --reports experiments/m1

Input CSV needs at least SMILES, protein-sequence and label columns (aliases in
esp_dti.datasets.schema are accepted). Writes:
  * processed standardized parquet/csv
  * a label-quality report (JSON)
  * split manifests under --splits (frozen, hashed)
  * a leakage report per split under --reports

The driver FAILS LOUDLY (non-zero exit) if any split has a CRITICAL leakage
finding, so a leaky split can never silently feed training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from esp_dti.datasets.leakage import audit_split
from esp_dti.datasets.manifest import SplitManifest
from esp_dti.datasets.splits import (
    cluster_cold_split,
    cold_split,
    cross_domain_split,
    joint_cold_split,
    random_split,
)
from esp_dti.datasets.standardize_dataset import standardize_dataset


def build_splits(df, seed, val_frac, test_frac, cross_domain=False) -> dict:
    splits = {
        "random": random_split(df, val_frac=val_frac, test_frac=test_frac, seed=seed),
        "drug_cold": cold_split(df, by="drug_id", val_frac=val_frac, test_frac=test_frac, seed=seed),
        "target_cold": cold_split(df, by="protein_id", val_frac=val_frac, test_frac=test_frac, seed=seed),
        "scaffold_cold": cold_split(df, by="scaffold_smiles", val_frac=val_frac, test_frac=test_frac, seed=seed),
        "drug_cluster_cold": cluster_cold_split(df, entity="drug", val_frac=val_frac, test_frac=test_frac, seed=seed),
        "target_cluster_cold": cluster_cold_split(df, entity="protein", val_frac=val_frac, test_frac=test_frac, seed=seed),
        "joint_cold": joint_cold_split(df, val_frac=val_frac, test_frac=test_frac, seed=seed),
    }
    if cross_domain:
        try:
            splits["cross_domain"] = cross_domain_split(df, seed=seed)
        except Exception as exc:
            print(f"[warn] cross_domain split skipped: {type(exc).__name__}: {exc}", file=sys.stderr)
    return splits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ESP-DTI M1 data pipeline")
    ap.add_argument("--input", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--reports", default="experiments/m1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--tautomer", action="store_true",
                    help="enable tautomer canonicalization (off by default; "
                         "skipped per-molecule when it would remove stereo)")
    ap.add_argument("--cross-domain", action="store_true",
                    help="also build the cluster-based cross-domain split "
                         "(MinHash protein clustering; approximate without MMseqs2)")
    args = ap.parse_args(argv)

    raw = pd.read_csv(args.input)
    print(f"[m1] loaded {len(raw)} raw rows from {args.input}")

    df, report = standardize_dataset(
        raw, dataset_name=args.name, canonical_tautomer=args.tautomer
    )
    df = df.reset_index(drop=True)

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(args.reports); reports_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{args.name}_standardized.csv", index=False)
    report.save(reports_dir / f"{args.name}_label_quality.json")
    print(f"[m1] standardized {report.n_rows_standardized} rows -> "
          f"{report.n_rows_after_dedup} after pair-dedup "
          f"({report.n_duplicate_pair_rows} duplicate pair-rows removed); "
          f"{report.n_drug_fail} drug / {report.n_protein_fail} protein failures; "
          f"prevalence={report.positive_prevalence}, conflicts={report.n_conflicting_pairs}")

    splits = build_splits(df, args.seed, args.val_frac, args.test_frac,
                          cross_domain=args.cross_domain)
    any_critical = False
    summary = {}
    for name, split in splits.items():
        man = SplitManifest.create(args.name, df, split)
        man_path = man.save(args.splits)
        rep = audit_split(df, split, dataset=args.name)
        rep.save(reports_dir / f"{args.name}_{name}_leakage.json")
        crit = rep.critical
        any_critical = any_critical or bool(crit)
        summary[name] = {
            "n_train": rep.n_train, "n_val": rep.n_val, "n_test": rep.n_test,
            "manifest": str(man_path), "critical_findings": [c["check"] for c in crit],
        }
        flag = "CRITICAL" if crit else "ok"
        print(f"[m1] split={name:13} train/val/test={rep.n_train}/{rep.n_val}/{rep.n_test} "
              f"leakage={flag} {[c['check'] for c in crit] if crit else ''}")

    (reports_dir / f"{args.name}_m1_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    if any_critical:
        print("[m1] FAIL: at least one split has CRITICAL leakage.", file=sys.stderr)
        return 1
    print("[m1] OK: all splits passed the leakage audit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
