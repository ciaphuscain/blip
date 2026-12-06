# Dataset Datasheet

The data actually used in this project, how it was processed, and the splits.
See `docs/datasets/dataset-plan.md` for the original plan and `docs/experiments/
m1-report.md` / `m4-report.md` for the processing reports.

## A. Prediction track — DrugBAN "Human" DTI benchmark

- **Content.** (drug SMILES, protein sequence, binary interaction label) triples.
- **Purpose.** Train/evaluate ESP-DTI-BLIP; study component benefit under
  leakage control.
- **Standardization (M1).** SMILES canonicalized/charge-normalized (RDKit);
  sequences validated; duplicates and label conflicts resolved; a label-quality
  report produced. Frozen manifests make partitions reproducible.
- **Splits.** Random (optimistic reference) plus **certified-clean cold**
  protocols: protein-homology cold (MinHash-LSH clustering) and drug-cluster
  cold (Tanimoto connected components). A leakage auditor checks train/test
  separation; the reference repo's own splits were shown to **leak** against
  these.
- **Known issues.** Binary labels conflate interaction with affinity; negatives
  are assumed, not measured; a protein binds many drugs, so contrastive
  "negatives" include false negatives (handled with duplicate-aware batching).

## B. Structural track — RCSB protein–ligand complexes

- **Content.** Six experimentally-determined complexes (PDB) with their
  co-crystal ligands (SDF):

  | PDB | ligand (resname) | note |
  |---|---|---|
  | 1IEP | STI (imatinib) | kinase (ABL) |
  | 3PBL | ETQ | dopamine D3 receptor |
  | 4DKL | BF0 | µ-opioid receptor |
  | 2RH1 | CAU (carazolol) | β2-adrenergic receptor |
  | 1STP | BTN (biotin) | streptavidin |
  | 3ERT | OHT (4-hydroxytamoxifen) | estrogen receptor |

- **Purpose.** Ingest → pocket extraction → train/evaluate ESP-DTI-Gen;
  provide native poses for the ESP-DTI-Eval docking-proxy validation.
- **Processing (M4).** Dependency-free PDB parse (no Biopython); altloc
  resolution; hydrogen handling; ligand selection by resname; pocket extraction
  via KD-tree within 8 Å; quality filtering; covalent-ligand detection (flagged);
  pocket capped to nearest atoms for CPU. Ligands read from SDF for correct bond
  orders. Hashed structural manifest.
- **Splits.** Cluster-cold structural split + audit (M4). At six complexes this
  is a **memorization regime**: adequate to validate the pipeline and measure the
  conditioning effect, not to train a usable generator.
- **Representation (M5).** Pocket-centered frame; ligand heavy-atom type vocab
  {C,N,O,S,F,P,Cl,Br,I,B}; pocket element vocab {C,N,O,S}.
- **Known issues / gaps.** Six complexes is 2–3 orders of magnitude too few to
  learn chemistry. Corpus-scale sources (PDBbind, CrossDocked, BindingMOAD;
  thousands of pockets) are **gated on blocked data hosts**, not on this code —
  every driver consumes any directory of M4 examples, so scaling is a data task.

## C. Provenance & ethics

- Downloaded PDB/SDF are treated as untrusted data (own directory, passed as
  args, scripts run with `python -I`).
- No personal or private data is used. Outputs are computational hypotheses, not
  drugs; nothing here is a clinical or safety claim.
- ESM-2 weights are downloaded from Hugging Face (classic path; `HF_HUB_DISABLE_
  XET=1` because the Xet CDN host is blocked in this environment).
