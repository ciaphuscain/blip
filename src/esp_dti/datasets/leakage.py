"""Leakage auditor (M1) — the gate that protects every downstream number.

Given a standardized DataFrame and a split (train/val/test index lists), audit
for information bleeding across the train/test boundary:

  * exact compound overlap   — same drug_id / InChIKey in train AND test
  * stereo-insensitive       — same connectivity key (InChIKey first block)
  * scaffold overlap         — shared Bemis-Murcko scaffolds (informational for
                               non-scaffold splits; must be ~0 for scaffold-cold)
  * near-duplicate compounds — Tanimoto >= threshold across the boundary
  * exact protein overlap    — same protein_id / seq_hash in train AND test
  * near-homolog proteins    — k-mer Jaccard >= threshold across the boundary
                               (approximate; MMseqs2 upgrade documented)
  * duplicate pairs          — same (drug, protein) pair in train AND test

Severity: EXPECTED (fine for this split type), WARN, or CRITICAL. The auditor
knows the split type so it does not, e.g., flag drug overlap on a random split
as critical, but it WILL flag any duplicate pair across the boundary anywhere.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class LeakageFinding:
    check: str
    severity: str  # EXPECTED | WARN | CRITICAL
    count: int
    detail: str = ""
    examples: list = field(default_factory=list)


@dataclass
class LeakageReport:
    dataset: str
    split_type: str
    n_train: int
    n_val: int
    n_test: int
    findings: list = field(default_factory=list)
    protein_identity_method: str = "approximate (k-mer Jaccard)"

    @property
    def critical(self) -> list:
        return [f for f in self.findings if f["severity"] == "CRITICAL"]

    @property
    def passed(self) -> bool:
        return len(self.critical) == 0

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict_report(self), indent=2, sort_keys=True), encoding="utf-8")
        return p


def asdict_report(r: LeakageReport) -> dict:
    return {
        "dataset": r.dataset,
        "split_type": r.split_type,
        "n_train": r.n_train,
        "n_val": r.n_val,
        "n_test": r.n_test,
        "protein_identity_method": r.protein_identity_method,
        "passed": r.passed,
        "findings": r.findings,
    }


def _overlap(a: set, b: set) -> set:
    return a & b


def _severity_for(check: str, split_type: str, count: int) -> str:
    """Decide severity given what the split is SUPPOSED to hold out."""
    if count == 0:
        return "EXPECTED"
    st = split_type
    if check == "duplicate_pairs":
        return "CRITICAL"  # never acceptable across the boundary
    if check in ("compound_exact", "compound_connectivity", "compound_near_dup"):
        if (st.startswith("cold:drug_id") or st.startswith("cluster_cold:drug")
                or st in ("joint_cold", "cross_domain")):
            return "CRITICAL"
        if st.startswith("cold:scaffold_smiles"):
            return "WARN"  # different molecules can share nothing yet exist; scaffolds are the control
        return "EXPECTED"  # random / target-cold allow shared drugs by design
    if check == "scaffold_overlap":
        if st.startswith("cold:scaffold_smiles"):
            return "CRITICAL"
        return "WARN"  # informational elsewhere (high overlap => memorization risk)
    if check in ("protein_exact", "protein_near_homolog"):
        if (st.startswith("cold:protein_id") or st.startswith("cluster_cold:protein")
                or st in ("joint_cold", "cross_domain")):
            return "CRITICAL"
        return "EXPECTED"
    return "WARN"


def audit_split(
    df: pd.DataFrame,
    split: dict,
    *,
    dataset: str = "dataset",
    tanimoto_threshold: float = 0.9,
    homology_threshold: float = 0.9,
    near_dup_cap: int = 2000,
    examples_per_check: int = 5,
) -> LeakageReport:
    """Audit one split dict ({train,val,test,meta}) over a standardized df."""
    split_type = str(split.get("meta", {}).get("type", "unknown"))
    tr, va, te = split["train"], split["val"], split["test"]
    report = LeakageReport(
        dataset=dataset, split_type=split_type,
        n_train=len(tr), n_val=len(va), n_test=len(te),
    )
    train_df, test_df = df.iloc[tr], df.iloc[te]

    def add(check, count, detail="", examples=None):
        report.findings.append(
            asdict(LeakageFinding(
                check=check, severity=_severity_for(check, split_type, count),
                count=count, detail=detail, examples=list(examples or [])[:examples_per_check],
            ))
        )

    # --- exact set overlaps (cheap) ---
    for check, col in (
        ("compound_exact", "inchikey"),
        ("compound_connectivity", "connectivity_key"),
        ("protein_exact", "seq_hash"),
    ):
        tr_set = set(train_df[col].dropna())
        te_set = set(test_df[col].dropna())
        ov = _overlap(tr_set, te_set)
        add(check, len(ov), detail=f"shared {col} between train and test", examples=sorted(ov))

    # scaffold overlap (ignore empty scaffolds from acyclic molecules)
    tr_scaf = set(s for s in train_df["scaffold_smiles"].dropna() if s)
    te_scaf = set(s for s in test_df["scaffold_smiles"].dropna() if s)
    scaf_ov = _overlap(tr_scaf, te_scaf)
    add("scaffold_overlap", len(scaf_ov),
        detail="shared Bemis-Murcko scaffolds", examples=sorted(scaf_ov))

    # duplicate pairs across the boundary (always critical if >0)
    tr_pairs = set(zip(train_df["drug_id"].astype(str), train_df["protein_id"].astype(str)))
    te_pairs = set(zip(test_df["drug_id"].astype(str), test_df["protein_id"].astype(str)))
    pair_ov = _overlap(tr_pairs, te_pairs)
    add("duplicate_pairs", len(pair_ov),
        detail="identical (drug,protein) pairs in train and test",
        examples=["||".join(p) for p in sorted(pair_ov)])

    # --- near-duplicate compounds (fingerprint; bounded) ---
    report.findings.append(_near_dup_compounds(
        train_df, test_df, split_type, tanimoto_threshold, near_dup_cap, examples_per_check))

    # --- near-homolog proteins (k-mer; bounded) ---
    report.findings.append(_near_homolog_proteins(
        train_df, test_df, split_type, homology_threshold, near_dup_cap, examples_per_check))

    return report


def _near_dup_compounds(train_df, test_df, split_type, threshold, cap, n_ex):
    from esp_dti.molecular.fingerprints import morgan_fp
    from rdkit import DataStructs

    tr_u = train_df.drop_duplicates("inchikey").head(cap)
    te_u = test_df.drop_duplicates("inchikey").head(cap)
    tr_fps = [(r["inchikey"], morgan_fp(r["drug_smiles"])) for _, r in tr_u.iterrows()]
    tr_fps = [(k, f) for k, f in tr_fps if f is not None]
    examples, hits = [], 0
    seen_test = set()
    for _, r in te_u.iterrows():
        f = morgan_fp(r["drug_smiles"])
        if f is None or not tr_fps:
            continue
        sims = DataStructs.BulkTanimotoSimilarity(f, [tf for _, tf in tr_fps])
        mx = max(sims) if sims else 0.0
        if mx >= threshold and r["inchikey"] not in seen_test:
            hits += 1
            seen_test.add(r["inchikey"])
            if len(examples) < n_ex:
                j = sims.index(mx)
                examples.append({"test": r["inchikey"], "train": tr_fps[j][0], "tanimoto": round(mx, 3)})
    sev = _severity_for("compound_near_dup", split_type, hits)
    return asdict(LeakageFinding(
        "compound_near_dup", sev, hits,
        detail=f"test compounds with Tanimoto>={threshold} to a train compound "
               f"(capped at {cap} uniques/side)", examples=examples))


def _near_homolog_proteins(train_df, test_df, split_type, threshold, cap, n_ex):
    """Approximate near-homolog detection via MinHash-LSH cluster sharing.

    Cluster all unique proteins (train + test) once with MinHash-LSH, then count
    test proteins whose cluster also contains a train protein. O(n), vs the
    O(n^2) k-mer double loop it replaces. Approximate; MMseqs2 is the accurate
    upgrade. The ``threshold`` maps to the MinHash band configuration.
    """
    from esp_dti.protein.similarity import (
        HOMOLOGY_BANDS,
        HOMOLOGY_NUM_PERM,
        HOMOLOGY_SEED,
        minhash_clusters,
    )

    tr_u = train_df.drop_duplicates("seq_hash").head(cap)
    te_u = test_df.drop_duplicates("seq_hash").head(cap)
    tr_hashes = tr_u["seq_hash"].tolist()
    te_hashes = te_u["seq_hash"].tolist()
    all_seqs = tr_u["sequence"].tolist() + te_u["sequence"].tolist()

    # Use the SHARED homology params/seed so this agrees with cluster_cold_split
    # by construction (subset clustering refines the split's full clustering).
    clusters = minhash_clusters(all_seqs, num_perm=HOMOLOGY_NUM_PERM,
                                bands=HOMOLOGY_BANDS, seed=HOMOLOGY_SEED)
    n_tr = len(tr_hashes)
    train_clusters = set(clusters[:n_tr])

    examples, hits = [], 0
    for i, h in enumerate(te_hashes):
        cid = clusters[n_tr + i]
        if cid in train_clusters:
            hits += 1
            if len(examples) < n_ex:
                examples.append({"test": h, "shared_cluster": int(cid)})
    sev = _severity_for("protein_near_homolog", split_type, hits)
    return asdict(LeakageFinding(
        "protein_near_homolog", sev, hits,
        detail="test proteins sharing a MinHash-LSH homology cluster with a train "
               f"protein (approximate; capped at {cap}/side; MMseqs2 upgrade pending)",
        examples=examples))
