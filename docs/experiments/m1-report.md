# M1 — Data Engineering & Leakage Control: Report

Status: in progress. Covers the standardization + split + leakage-audit pipeline
and findings on the real **DrugBAN Human** benchmark (6,728 rows,
`SMILES,Protein,Y`; source: peizhenbai/DrugBAN `datasets/human/full.csv`).

## What M1 delivers

- `esp_dti.molecular.standardize` — RDKit standardization (salt strip, charge
  normalize, stereo-preserving canonical SMILES, InChIKey, Murcko scaffold).
- `esp_dti.molecular.fingerprints` — cached Morgan/MACCS + Tanimoto.
- `esp_dti.protein.standardize` — AA-sequence validation/normalization + hashing.
- `esp_dti.protein.similarity` — MinHash-LSH homology clustering (approximate;
  MMseqs2 is the accurate upgrade).
- `esp_dti.datasets.standardize_dataset` — raw table → normalized schema +
  label-quality report + **pair deduplication**.
- `esp_dti.datasets.splits` — random, drug/target/scaffold-cold, joint-cold,
  cross-domain cluster split.
- `esp_dti.datasets.leakage` — cross-boundary leakage auditor with severities.
- `esp_dti.datasets.manifest` — frozen, hashed split manifests.
- `scripts/run_m1.py` — driver; **exits non-zero on any CRITICAL leakage**.

## Findings on real data

### F1 — Duplicate-pair leakage in the naive random split (CRITICAL)
The Human benchmark contains **737 duplicate pair-rows** (same drug+protein
appearing more than once; 5,991 unique pairs out of 6,728). A naive random split
scatters copies of the same pair across train and test — the auditor flagged
**157 duplicate pairs across the train/test boundary** on the random split.
**Fix:** standardization now deduplicates identical (drug, protein) pairs by
default, removing the leakage at its source. The auditor still treats any
residual cross-boundary duplicate pair as CRITICAL.

### F2 — Tautomer canonicalization strips stereochemistry
RDKit's `TautomerEnumerator.Canonicalize` collapsed both alanine enantiomers to
`CC(N)C(=O)O`, destroying the stereocenter — a violation of the "do not collapse
stereoisomers" invariant. **Fix:** tautomer canonicalization is off by default;
when enabled it is skipped per-molecule if it would remove stereo, flagged
`tautomer_skipped_stereo_loss`. Dedup uses the full stereo-aware InChIKey.

### F3 — Standardization quality (Human)
0 drug failures, 0 protein failures, 2,631 unique drugs, 2,001 unique proteins,
50% positive prevalence (balanced — DrugBAN's curated negatives), 0 label
conflicts. (See `human_label_quality.json`.)

### F4 — Entity-ID cold splits leak; cluster-cold splits fix it
Holding out whole drug/protein **IDs** is NOT enough: different IDs can be
near-duplicate drugs or near-identical proteins. On Human, the auditor measured:

| Split | near-dup drugs across boundary | near-homolog proteins |
|---|---|---|
| `drug_cold` (by drug_id) | 77 (+60 connectivity) | — |
| `drug_cluster_cold` (Tanimoto+connectivity components) | **0** | — |
| `target_cold` (by protein_id) | — | 12 |
| `target_cluster_cold` (shared-seed MinHash-LSH) | — | **0** |

**Fix & guarantee:** cluster-cold splits hold out whole similarity clusters using
the *same deterministic definitions the auditor uses* (single-linkage Tanimoto≥0.9
+ InChI-connectivity for drugs; shared-seed MinHash-LSH for proteins). Because
subset clustering refines the full clustering, cross-boundary leakage at that
threshold is zero by construction — confirmed on real data. `scaffold_cold`,
`drug_cluster_cold` and `target_cluster_cold` are the **certified-clean cold
protocols** M2 should train/evaluate on.

### F5 — Tautomer vs. Tanimoto identity disagree
Because tautomer canonicalization is off (F2), tautomer pairs keep distinct
fingerprints (Tanimoto separates them) yet share an InChI connectivity block.
The drug cluster-cold split therefore unions on **both** Tanimoto≥0.9 **and**
shared connectivity key, so it agrees with the connectivity leakage check.

## Performance

Initial pipeline was ~3 min on 6.7k rows; now **~20 s** (all 8 splits + audits +
cross-domain). Hot paths fixed: cached Morgan fingerprints; O(n²) protein
near-homolog replaced with O(n) MinHash-LSH cluster sharing; connected-component
drug clustering via fast BulkTanimoto; cross-domain made opt-in.

## Known limitations / M1+ upgrades
- Protein identity is approximate (MinHash-LSH / k-mer). MMseqs2 integration is
  the accurate upgrade (hook: `protein.similarity.mmseqs_available`).
- The exact MlanDTI/DrugBAN split specification the baseline used must be
  obtained for strict M2 comparability (our splits are reproducible but may
  differ from theirs).
- Conflicting pairs are flagged, not auto-resolved; dedup keeps first-seen label.
- `joint_cold` and `cross_domain` still show residual CRITICAL leakage: they hold
  out raw entity IDs / use coarser clustering, so near-duplicate drugs and
  near-identical proteins can still cross the boundary. They are the strictest,
  best-effort protocols; a fully certified joint split (cluster-based on BOTH
  drug and protein) and MMseqs2-based cross-domain are M1+ follow-ups. For M2,
  use the certified-clean `scaffold_cold`, `drug_cluster_cold` and
  `target_cluster_cold`.
- Near-dup/homology thresholds (Tanimoto 0.9, MinHash bands=16) are tunable; they
  define "too similar" and should be revisited against the biology in M2.
