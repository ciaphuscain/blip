# Dataset Plan (M0 → M1)

Two separate pipelines: **prediction** (BLIP) and **generation** (Gen). They are
never merged; their objectives and evaluation protocols differ.

## 1. Prediction datasets (BLIP)

Start small (CPU-fast) and scale:

| Dataset | Scale (approx, per paper) | Why | License note |
|---|---|---|---|
| Human | 2,726 drugs / 2,001 proteins | Small, balanced; matches baseline; CPU-fast | Verify at ingest |
| C. elegans | 1,767 / 1,876 | Small, balanced; baseline | Verify at ingest |
| BioSNAP | 4,510 / 2,181 | Mid-scale; in- & cross-domain | Verify at ingest |
| BindingDB | 14,643 / 2,623 | Larger, redundant; stress generalization; affinity available | Verify at ingest |
| ChEMBL | large | Optional affinity regression source | CC BY-SA; check |

Each dataset gets a **datasheet** (`docs/datasets/<name>.md`): source, version,
license, collection date, counts, label definition, assay types, endpoints,
units, organisms, target IDs, missing values, duplicates, limitations.

**Reproduction note:** the baseline states all methods used the same partitions
and preprocessing as the MlanDTI datasets. M2 must obtain or reconstruct that
exact split specification, or reproduction is not comparable.

## 2. Molecular standardization (M1, RDKit)

Pipeline: parse SMILES → sanitize → strip salts/solvent fragments → normalize
charges → documented canonical tautomer → **preserve stereochemistry** →
canonical SMILES + InChIKey (dedup key) → map back to original records.
Record every rejected molecule and why. Do not collapse distinct stereoisomers.

Baseline drug features to reproduce: Morgan (r=2, 2048 bits) ∥ MACCS (167) ∥
RDKit descriptors. Graph/ChemBERTa features are extension pathways (M3).

**M1 finding — tautomer canonicalization vs. stereochemistry.** RDKit's
`TautomerEnumerator.Canonicalize` can strip stereochemistry at centers it deems
tautomer-labile (observed: both alanine enantiomers → `CC(N)C(=O)O`, losing the
stereocenter). Because "do not collapse stereoisomers" is a hard invariant,
tautomer canonicalization is **off by default**; when explicitly enabled it is
applied per-molecule only if it does not remove stereo, and any skip is recorded
as the flag `tautomer_skipped_stereo_loss`. Dedup therefore uses the full
(stereo-aware) InChIKey; the connectivity key (InChIKey first block) is used only
for stereo-insensitive *grouping* in the leakage audit, never to merge records.

## 3. Protein standardization (M1)

UniProt ID, canonical sequence, species, isoform/construct distinction
preserved. Dedup by sequence; record homologs for the leakage audit. ESM-2
embeddings extracted once and **cached to disk** (keyed by model + sequence
hash) so CPU runs never recompute.

## 4. Label handling

Keep **separate**: confirmed positives, measured negatives, unobserved pairs,
weak/ambiguous, conflicting. Do **not** auto-label unobserved as negative
(A-02). Default to PU-aware / curated negative sampling; preserve affinity as
regression where available, with documented thresholds/units. Record class
prevalence per split.

## 5. Leakage audit (dedicated, runs before training)

- Compound: InChIKey / Bemis-Murcko scaffold overlap; salt/tautomer/stereo
  collisions across splits.
- Protein: sequence identity (MMseqs2) + family overlap across splits.
- Pair/complex: duplicate and near-duplicate pairs.
- Preprocessing: fit all data-dependent transforms on **train only**.
- Output: a leakage report + frozen, hashed split manifests under
  `data/splits/`.

## 6. Required splits (BLIP)

random/warm (sanity only) · drug-cold · scaffold-cold · target-cold ·
family-controlled · joint drug+target-cold · cross-domain cluster-based
(ECFP4 drug clusters + PSC protein clusters, DrugBAN-style) · temporal/external
where available. A single random split is never evidence of generalization.

Baseline ratios: Human/C.elegans 80/10/10; BindingDB/BioSNAP 70/10/20;
cold-start = 70% entities' pairs train, 30% held out then 30:70 val:test.

## 7. Generation datasets (Gen, M4)

CrossDocked2020 (standard; note its docked-pose caveats) and/or PDBbind /
Binding MOAD. Structure prep: chain/altloc selection, missing atoms/residues,
protonation + H placement, ligand bond-order perception, deliberate handling of
waters/metals/cofactors (not blanket-stripped), pocket extraction, quality
filtering. Leakage-controlled splits by pocket/sequence similarity. Datasheet as
above.
