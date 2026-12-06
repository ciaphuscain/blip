"""Standardize a raw DTI table into the normalized schema + a label-quality
report (M1).

Responsibilities:
  * standardize every drug SMILES and protein sequence (recording failures);
  * assign canonical IDs (InChIKey / seq hash) when none were provided;
  * detect duplicate pairs and LABEL CONFLICTS (same pair, disagreeing labels);
  * report class prevalence and entity counts.

It does NOT fabricate negatives and does NOT merge stereoisomers. Unobserved
pairs are simply absent (handled as unlabeled downstream, per assumption A-02).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from esp_dti.datasets.schema import STD_COLUMNS, resolve_columns
from esp_dti.molecular.standardize import standardize_smiles
from esp_dti.protein.standardize import standardize_sequence


@dataclass
class LabelQualityReport:
    dataset: str
    n_raw_rows: int = 0
    n_drug_fail: int = 0
    n_protein_fail: int = 0
    n_rows_standardized: int = 0
    n_rows_after_dedup: int = 0
    n_pairs_unique: int = 0
    n_duplicate_pair_rows: int = 0
    n_conflicting_pairs: int = 0
    n_unique_drugs: int = 0
    n_unique_proteins: int = 0
    n_positives: int = 0
    n_negatives: int = 0
    positive_prevalence: float = 0.0
    drug_fail_reasons: dict[str, int] = field(default_factory=dict)
    protein_fail_reasons: dict[str, int] = field(default_factory=dict)
    conflicting_examples: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8")
        return p


def _count(reasons: dict[str, int], key: str) -> None:
    reasons[key] = reasons.get(key, 0) + 1


def standardize_dataset(
    raw: pd.DataFrame,
    *,
    dataset_name: str = "dataset",
    strip_salts: bool = True,
    normalize_charges: bool = True,
    canonical_tautomer: bool = False,
    label_type: str = "binary",
    deduplicate_pairs: bool = True,
) -> tuple[pd.DataFrame, LabelQualityReport]:
    """Return (standardized_df, report). standardized_df has STD_COLUMNS."""
    cols = resolve_columns(raw.columns)
    report = LabelQualityReport(dataset=dataset_name, n_raw_rows=int(len(raw)))

    # Cache standardization so repeated SMILES/sequences are processed once.
    mol_cache: dict[str, Any] = {}
    prot_cache: dict[str, Any] = {}
    rows: list[dict] = []

    for i, r in raw.iterrows():
        smi = r[cols["smiles"]]
        seq = r[cols["sequence"]]

        if smi not in mol_cache:
            mol_cache[smi] = standardize_smiles(
                smi, strip_salts=strip_salts, normalize_charges=normalize_charges,
                canonical_tautomer=canonical_tautomer,
            )
        if seq not in prot_cache:
            prot_cache[seq] = standardize_sequence(seq)

        sm = mol_cache[smi]
        sp = prot_cache[seq]

        if not sm.ok:
            report.n_drug_fail += 1
            _count(report.drug_fail_reasons, sm.reason)
            continue
        if not sp.ok:
            report.n_protein_fail += 1
            _count(report.protein_fail_reasons, sp.reason)
            continue

        try:
            label = int(r[cols["label"]])
        except (ValueError, TypeError):
            _count(report.drug_fail_reasons, "unparseable_label")
            continue

        drug_id = str(r[cols["drug_id"]]) if cols["drug_id"] else sm.inchikey
        protein_id = str(r[cols["protein_id"]]) if cols["protein_id"] else sp.seq_hash
        value = r[cols["value"]] if cols["value"] else None
        units = r[cols["units"]] if cols["units"] else None

        rows.append(
            {
                "drug_id": drug_id,
                "drug_input_smiles": smi,
                "drug_smiles": sm.canonical_smiles,
                "inchikey": sm.inchikey,
                "connectivity_key": sm.connectivity_key,
                "scaffold_smiles": sm.scaffold_smiles,
                "protein_id": protein_id,
                "sequence": sp.sequence,
                "seq_hash": sp.seq_hash,
                "seq_len": sp.length,
                "label": label,
                "label_type": label_type,
                "value": value,
                "units": units,
                "source_row": int(i),
            }
        )

    df = pd.DataFrame(rows, columns=STD_COLUMNS)
    report.n_rows_standardized = int(len(df))

    if len(df):
        pair_key = df["drug_id"].astype(str) + "||" + df["protein_id"].astype(str)
        df = df.assign(_pair=pair_key)

        # Conflicts: a pair appearing with >1 distinct label.
        label_nunique = df.groupby("_pair")["label"].nunique()
        conflicting = label_nunique[label_nunique > 1].index.tolist()
        report.n_conflicting_pairs = int(len(conflicting))
        for pk in conflicting[:20]:
            sub = df[df["_pair"] == pk]
            report.conflicting_examples.append(
                {"pair": pk, "labels": sorted(sub["label"].unique().tolist())}
            )

        report.n_pairs_unique = int(df["_pair"].nunique())
        report.n_duplicate_pair_rows = int(len(df) - report.n_pairs_unique)
        report.n_unique_drugs = int(df["drug_id"].nunique())
        report.n_unique_proteins = int(df["protein_id"].nunique())
        report.n_positives = int((df["label"] == 1).sum())
        report.n_negatives = int((df["label"] == 0).sum())
        total = report.n_positives + report.n_negatives
        report.positive_prevalence = round(report.n_positives / total, 4) if total else 0.0

        if deduplicate_pairs and report.n_duplicate_pair_rows:
            # Collapse identical (drug, protein) pairs to one row (keep first).
            # This removes the duplicate-pair leakage a random split would create.
            # Conflicting pairs are already flagged above; dedup keeps the first
            # seen label, so resolve conflicts upstream if any were reported.
            df = df.drop_duplicates(subset=["_pair"], keep="first").reset_index(drop=True)
        df = df.drop(columns=["_pair"])

    report.n_rows_after_dedup = int(len(df))

    report.notes.append(
        "Negatives are taken as provided; unobserved pairs are absent, not "
        "labelled negative (assumption A-02). Stereoisomers are not merged."
    )
    if report.n_conflicting_pairs:
        report.notes.append(
            f"{report.n_conflicting_pairs} pair(s) carry conflicting labels; "
            "resolve before training (keep positive, drop, or follow assay priority)."
        )

    return df, report
