# ESP-DTI: Research Report

An integrated, CPU-reproducible framework for computational drug discovery in
three decoupled subsystems — **prediction** (ESP-DTI-BLIP), **generation**
(ESP-DTI-Gen), and **independent evaluation** (ESP-DTI-Eval) — built milestone by
milestone (M0–M10) with an evidence gate at each step. This report is the
capstone: it states what was built, what the results show, and — as prominently —
what they do not.

> **Framing.** Everything here produces *computational hypotheses for further
> investigation, not experimentally validated drugs.* Docking scores are not
> measured affinities; predicted ADMET is not a safety result. The most important
> results in this project are honest negatives and honest "we cannot tell at this
> scale" statements.

## 1. Problem & scope

Drug–target interaction (DTI) prediction, target-conditioned 3D molecule
generation, and candidate evaluation are usually studied in isolation and often
reported optimistically (leaky splits, affinity claims from docking, invalid
molecules quietly dropped). ESP-DTI's thesis is methodological: build the three
pieces so that (a) one codebase runs on CPU and GPU, (b) data-leakage control
gates every claim, (c) the evaluator is independent of the generator, and
(d) nothing is hidden — negatives, invalid outputs, and uncertainty are
first-class.

## 2. Governing principles (held throughout)

1. **Scientific correctness before architectural complexity.**
2. **CPU compatibility mandatory** — GPU changes scale/speed, never whether a
   feature exists (verified: the full suite and every driver run CPU-only).
3. **Data integrity / leakage control is P0.**
4. **No fabrication** — uncertainty, failures and limitations are documented.
5. **Interaction ≠ affinity; outputs are hypotheses, not drugs.**

## 3. Methods & findings by subsystem

### 3.1 Data & leakage control (M1, M4)
Prediction data (DrugBAN Human) is standardized with frozen manifests and two
**certified-clean cold** split protocols (protein-homology via MinHash-LSH;
drug-cluster via Tanimoto components); a leakage auditor enforces separation and
**found the reference repo's splits to leak**. Structural data (6 RCSB complexes)
is ingested dependency-free (parse→prep→pocket→quality→manifest), with covalent
ligands flagged and a clean leakage audit. See `datasets/datasheet.md`.

### 3.2 ESP-DTI-BLIP — prediction (M2, M3)
Reproduced the baseline (dual encoders, symmetric InfoNCE, PSS curriculum; 6
paper-vs-code discrepancies documented), then ablated extensions under a
certified-clean cold split (3 seeds). **Findings, mostly negative:** ESM-2 helps
modestly (+~0.03 AUROC); the contrastive ITC head is architecturally inert;
curriculum and cross-attention do not help discrimination; ITM aids only
calibration; a plain MLP is the best discriminator; MC-dropout uncertainty is
informative. Reported as evidence *against* unneeded complexity.

### 3.3 ESP-DTI-Gen — generation (M5, M6)
A pocket-conditioned generator over ligand coordinates + atom types on an
**E(3)-equivariant** EGNN (equivariance unit-tested to 1e-4), with two
interchangeable formulations behind one interface: DDPM diffusion and rectified
**flow matching**. Results: reconstruction RMSD is monotonic in noise and **flow
reconstructs tighter than diffusion at every level** (0.64/1.85/3.10 vs.
1.19/2.93/4.30 Å). A **valence-aware decoder** raises de-novo connectivity
validity **0%→100%** (single-bond graphs — bond orders not perceived). A
noise-fixed **pocket-swap counterfactual** shows **genuine pocket conditioning**
(self<cross RMSD for both methods; correct pocket best 4/6). A documented,
unit-tested limitation: the distance-only network is **reflection-invariant and
cannot distinguish enantiomers**.

### 3.4 ESP-DTI-Eval — independent evaluation (M7)
A generator-independent evaluator: RDKit validity/QED/descriptors, PAINS alerts,
Ertl synthetic accessibility, named ADMET developability rules, and a docking
**pose-score proxy that must pass validation before it ranks anything**. The
first (naive contact) proxy **failed** native-pose recognition (0/6) — the gate
caught it — and a Lennard-Jones proxy **passes** (6/6). Ranking keeps invalid
candidates (placed last) and redistributes the docking weight for pose-free
candidates. No docking *engine* is installed, so affinity is never claimed; the
engine interface exists for a real tool to drop in.

### 3.5 Integration & evidence (M8, M9)
`esp_dti.pipeline` wires generate→evaluate with provenance. End-to-end, the
evaluator — blind to origin — ranks native ligands **#1** and generated
candidates below, for the right reasons (generated blobs: SA 5.7–8.8 and docking
2.1→−1.6 vs. native 2.33/7.58). M9 consolidates evidence: the trained generator
**beats a random-cloud null on every axis** (docking 0.19 vs. −1.61) yet sits
**far below real ligands** (6.99); leave-one-pocket-out generalization is
**inconclusive at n=6** (held-out 2.89 ≈ train 3.06 Å); sampling is
**high-variance** (docking std 1.68); CPU perf is ~0.18 s/epoch, 0.87 s/sample.

## 4. What the project demonstrates

- A correct, leakage-audited, CPU-reproducible pipeline spanning prediction,
  generation and evaluation, with typed contracts and provenance.
- That careful evaluation **ranks real molecules above generated ones** and
  **catches a bad docking score before it is used** — the honesty machinery works.
- That the generator learned *some* pocket geometry (beats noise; genuine
  conditioning) using an equivariant architecture and two generative families.

## 5. What the project does NOT claim (limitations)

- **No usable de novo generator.** Six complexes = memorization regime; outputs
  are single-bond connectivity graphs; generation is high-variance; generalization
  is unproven (unanswerable at n=6).
- **No affinity.** Docking is a validated geometric proxy, not an engine or a
  search.
- **No chirality.** The generator is reflection-invariant.
- **No external validation.** External corpora (PDBbind/CrossDocked), a real
  docking engine (Vina/smina), and wet-lab validation are **gated/unavailable** —
  a stated gap, not an oversight. Every driver consumes any directory of examples,
  so scaling is a data task, not a code one.
- **Prediction gains are small and dataset-specific.**

## 6. Reproduce & assess

- Run `python -I scripts/demo.py` for the whole stack on synthetic data in
  seconds; see `reproduction.md` for the real-data milestone drivers.
- `evidence-ledger.md` maps **every important claim to a test/run/report**.
- `model-cards.md` gives per-subsystem intended use, metrics and limits.
- Per-milestone analyses: `experiments/m{1..9}-report.md`. Architecture +
  diagrams: `architecture/overview.md`. Full test suite: **120 passed**, CPU-only.

## 7. Conclusion

ESP-DTI delivers the *method* it set out to: three correct, decoupled subsystems
that behave honestly under integration — leakage-controlled, uncertainty-aware,
hiding neither invalid molecules nor negative results, and refusing to call a
geometric proxy an affinity. The scientific ceiling here is set by data access,
not by the code, and the report says so plainly. The highest-value outputs are
the negatives: unneeded BLIP components don't help, a plausible docking score
failed its validation gate, and generation at this scale beats noise but not real
chemistry. That is the project working as designed.
