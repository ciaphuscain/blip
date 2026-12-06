# ESP-DTI Model Cards

Three independently-trainable subsystems. Each card states intended use, data,
metrics, and limitations honestly. **Global statement:** all outputs are
*computational hypotheses for further investigation, not experimentally
validated results*. Docking scores are not measured affinities; predicted ADMET
is not a safety result.

---

## 1. ESP-DTI-BLIP — drug–target interaction prediction

**What it is.** Dual-encoder DTI classifier: ESM-2 protein embeddings (frozen,
cached) + RDKit drug features (Morgan∥MACCS∥descriptors) → projection → symmetric
InfoNCE alignment + PSS curriculum → MLP classifier; optional BLIP-style
cross-attention + ITM matching head.

**Intended use.** Rank/triage candidate (drug, target) pairs and study which
architectural components help under leakage-controlled evaluation. Research only.

**Training data.** DrugBAN "Human" DTI benchmark, standardized and split with M1
certified-clean cold protocols (protein-homology and drug-cluster cold).

**Metrics (M3, cluster-cold, 3 seeds).** ESM encoder vs. simple: **+~0.03
AUROC**. ITC contrastive head: architecturally **inert** here. Curriculum and
cross-attention: **no** measurable discrimination benefit. ITM: helps
**calibration**, not discrimination. Plain MLP: best discriminator. MC-dropout
uncertainty: informative. Reference-repo splits: shown to **leak**.

**Limitations.** Benefits are small and dataset-specific; contrastive loss over
DTI must handle false negatives (a protein binds many drugs) — treated with
duplicate-aware batching, still a caveat. Calibration is validation-fit. No claim
of transfer beyond the demonstrated benchmark.

**Evidence.** `docs/experiments/m3-report.md`; `tests/test_blip_m3.py`; ledger
rows 3–6.

---

## 2. ESP-DTI-Gen — target-conditioned 3D molecular generation

**What it is.** Pocket-conditioned generator over ligand atom coordinates + types
on an E(3)-equivariant EGNN. Two interchangeable formulations behind one
interface: cosine-schedule DDPM diffusion and rectified flow matching. Empirical
size prior; valence-aware decoder to molecules.

**Intended use.** Research demonstrator for structure-based generation machinery
and conditioning analysis. **Not** a usable de novo designer.

**Training data.** Six RCSB protein–ligand complexes ingested by M4
(memorization regime). No corpus-scale data (gated on blocked hosts).

**Metrics (M5–M6, M9).** E(3)-equivariance unit-tested to 1e-4. Reconstruction
RMSD monotonic in noise (flow 0.64/1.85/3.10 Å; diffusion 1.19/2.93/4.30 Å) —
flow tighter. Connectivity validity 0%→100% (valence decoder; **single-bond
graphs, bond orders not perceived**). Pocket conditioning (noise-fixed swap):
self<cross RMSD both methods, correct pocket best 4/6. Beats a random-cloud null
on every axis (docking 0.19 vs −1.61) but far below native (6.99). High sampling
variance (docking std 1.68).

**Limitations.** Memorization regime; single-bond connectivity only;
**reflection-invariant → cannot distinguish enantiomers** (unit-tested); fixed
pocket frame (not zero-CoM EDM); atom count from an n=6 empirical prior;
generalization unproven (LOO inconclusive at n=6).

**Evidence.** `docs/experiments/m5-,m6-,m9-report.md`; `tests/test_gen_m5.py`,
`tests/test_gen_m6.py`; ledger rows 8–13, 20–23.

---

## 3. ESP-DTI-Eval — independent evaluation + ranking

**What it is.** Generator-independent evaluator: RDKit validity/QED/descriptors,
PAINS alerts, Ertl synthetic accessibility, named ADMET developability rules, and
a **validated** geometric docking pose-score proxy; transparent ranking.

**Intended use.** Score and rank candidate molecules (and poses) and triage them,
hiding no invalid candidate. Research only.

**Data / dependencies.** No training data (rules + RDKit computations + Ertl
fragment DB). Docking proxy validated by native-pose recognition on the available
complexes.

**Metrics (M7).** SA/QED/PAINS correct on reference molecules (tests). Docking
gate: the naive contact proxy **failed** native-pose recognition (0/6); the
Lennard-Jones proxy **passes** (6/6, mean frac-below 1.0). Ranking keeps invalid
candidates last; redistributes docking weight for pose-free candidates.

**Limitations.** **No docking engine** here → geometric *proxy*, not affinity and
not a conformational search; the `ExternalDockingEngine` interface exists for a
real engine to drop in. ADMET are rules, not trained models; BBB/GI heuristics
coarse. Composite weights are a documented heuristic, not learned. Validation
here overlaps the ranked set (demonstration; use held-out in production).

**Evidence.** `docs/experiments/m7-report.md`; `tests/test_eval_m7.py`; ledger
rows 14–17.

---

## Integrated pipeline (M8)

`esp_dti.pipeline.run_generate_evaluate` wires Gen→Eval with provenance; the
evaluator, blind to candidate origin, ranks native ligands #1 and generated
candidates below them for the right reasons (generated: high SA, low docking).
Invalid candidates and decode failures are carried through as flagged records.
Evidence: `docs/experiments/m8-report.md`; `tests/test_pipeline_m8.py`; rows 18–19.
