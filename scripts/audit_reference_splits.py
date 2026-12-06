"""M3-F: audit the reference ESP-DTI splits with the M1 leakage auditor.

Loads a reference index-CSV dataset (train/valid/test), standardizes WITHOUT
pair-deduplication (to preserve the splits exactly as released), then runs
``audit_split`` to quantify cross-boundary leakage the reference's own split may
carry. Writes one JSON report per split protocol.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from esp_dti.datasets.leakage import audit_split
from esp_dti.datasets.standardize_dataset import standardize_dataset
from esp_dti.dti_blip.data import load_reference_split


def build_df_and_split(data_root: Path):
    frames, bounds, cursor = [], {}, 0
    for name, sub in (("train", "train"), ("val", "valid"), ("test", "test")):
        sa = load_reference_split(data_root / sub)
        n = len(sa.label)
        frames.append(pd.DataFrame({"SMILES": sa.smiles, "Protein": sa.sequence, "Y": sa.label}))
        bounds[name] = list(range(cursor, cursor + n))
        cursor += n
    raw = pd.concat(frames, ignore_index=True)
    # Keep every row (no dedup) so positional indices stay aligned to the splits.
    std, _ = standardize_dataset(raw, dataset_name="ref", deduplicate_pairs=False)
    assert len(std) == len(raw), f"row count changed ({len(raw)}->{len(std)}); alignment broken"
    split = {"train": bounds["train"], "val": bounds["val"], "test": bounds["test"],
             "meta": {"type": "cold:drug_id+target_id"}}
    return std, split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--name", required=True, help="label for the report, e.g. human-cold")
    ap.add_argument("--split-type", default="cold:drug_id+target_id",
                    help="what the split claims to hold out (drives severity)")
    ap.add_argument("--out-dir", default="docs/experiments/m3-runs/leakage")
    args = ap.parse_args()

    std, split = build_df_and_split(Path(args.data_root))
    split["meta"]["type"] = args.split_type
    report = audit_split(std, split, dataset=args.name)

    out = Path(args.out_dir) / f"{args.name}-leakage.json"
    report.save(out)
    print(f"{args.name}: passed={report.passed} | n_train={report.n_train} "
          f"n_test={report.n_test}")
    for f in report.findings:
        if f["severity"] != "EXPECTED":
            print(f"  [{f['severity']}] {f['check']}: {f['count']} — {f['detail']}")
    print(f"report: {out}")
    print(json.dumps([{k: f[k] for k in ('check', 'severity', 'count')}
                      for f in report.findings], indent=2))


if __name__ == "__main__":
    main()
