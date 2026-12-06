# ESP-DTI — Project Specification (M0)

## 1. Purpose

Develop a scientifically defensible, reproducible, CPU-compatible and
GPU-accelerated framework that goes from a protein target to prioritized,
independently-evaluated molecular hypotheses:

> target → binding-pocket representation → conditional molecular generation →
> chemical reconstruction → independent evaluation → candidate prioritization.

Outputs are **computational hypotheses for subsequent investigation**, never
claims of validated drugs.

## 2. The three systems

| System | Type | Question it answers | Milestones |
|---|---|---|---|
| ESP-DTI-BLIP | Discriminative | Does this (drug, protein) pair interact, under this dataset's label definition? | M2–M3 |
| ESP-DTI-Gen | Generative | What molecule might fit this pocket? | M5–M6 |
| ESP-DTI-Eval | Evaluative | Which generated candidates survive independent scrutiny? | M7 |

They share molecular/protein/dataset/experiment infrastructure but keep
independent objectives, checkpoints and validation.

## 3. Scope

- **In scope:** small-molecule ligands; protein targets; DTI classification;
  affinity regression where data supports it; pocket-conditioned 3D generation;
  independent computational evaluation (chemistry, docking, ADMET, synthetic
  accessibility, optional MD).
- **Out of scope (initially):** macromolecular/biologic therapeutics; wet-lab
  validation; any claim of clinical or biological efficacy.

### Terminology (used precisely)

- **DTI classification** — predict a binary interaction label under a defined
  dataset/assay context.
- **Affinity prediction** — estimate a quantitative endpoint (pIC50/pKd/pKi) from
  harmonized data.
- **Structure-based generation** — generate a molecule conditioned on a
  binding-site representation.
- **Pose generation** — generate/predict a ligand's 3D placement in a pocket.
- **Candidate evaluation / prioritization** — assess and rank hypotheses with
  independent computational evidence.

Binary interaction probability is **not** quantitative affinity. A predicted
interaction is **not** a viable therapeutic.

## 4. Governing principles

1. Scientific correctness before architectural complexity.
2. Every major component needs: purpose, rationale, sound implementation,
   validation, evidence of contribution, documented limitations.
3. One codebase, CPU + GPU (Part III). CPU execution is mandatory.
4. Data integrity (leakage control, honest negatives) is the top priority (P0).
5. Honest reporting of uncertainty, failures and limitations.

## 5. What ESP-DTI-BLIP actually is (grounded in the reference paper)

The reference "ESP-DTI" (Wu et al., AAAI-26) is itself:

- **Drug encoder:** RDKit features — Morgan fingerprints ∥ MACCS keys ∥
  molecular descriptors (concatenated). *Not* a graph net or ChemBERTa.
- **Protein encoder:** ESM-2 residue embeddings → mean pool, plus a transformer
  block (multi-head self-attention + FFN) on top.
- **Alignment:** projection heads → L2-normalize → learnable-temperature
  symmetric InfoNCE (CLIP-style), bidirectional.
- **Curriculum (PSS):** confidence-based *hard-first* sample selection; easy set
  = {x : max-prob ≥ α_t}, trained primarily on the hard set; α annealed from
  0.90 toward a floor; easy-subset recall when |hard|/|S₀| < 0.50.
- **Classifier:** concatenated aligned embeddings → 2-layer MLP → sigmoid.
- **Objective:** `L_total = L_cls + λ_clip·L_clip + λ_contrast·L_contrast`
  (λ values **not stated in the paper** — reproduction gap).

**Our extensions (M3), evaluated by ablation, not assumed to help:**
BLIP-style pair-specific bidirectional cross-attention (drug atoms ↔ protein
residues) + an interaction-matching (ITM) head; optional graph/ChemBERTa drug
encoder; optional geometric protein pathway.

## 6. Acceptance for M0

- [x] Repository skeleton with meaningful module boundaries.
- [x] Centralized device management, config system, seeding, run manifest.
- [x] CPU test suite green with no torch installed.
- [x] Committed specification, literature review, dataset plan, compute
      feasibility, execution matrix, roadmap, ADRs, assumption register.
- [ ] Reference baseline code reviewed (M2 entry; repo attached when M2 starts).
