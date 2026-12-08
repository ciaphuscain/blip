# ESP-DTI: Research Report

An integrated, CPU-reproducible framework for computational drug discovery in
three decoupled subsystems — **prediction** (ESP-DTI-BLIP), **generation**
(ESP-DTI-Gen → ESP-DTI-BLIP-Gen), and **independent evaluation** (ESP-DTI-Eval) —
built milestone by milestone (M0–M12, then the BG-gate connectivity fix and the
C1–C5 BLIP-Gen build) with an evidence gate at each step. This report is the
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

### 3.6 Bond-aware generation, the connectivity pivot, and BLIP-Gen (M11–M12, BG-gate, C1–C5)
The coordinate generator above produced **single-bond** graphs and, de novo,
**disconnected** point clouds. The build past M10 addressed both, and its most
important results are again honest.

- **M11–M12 — bonds become a generated variable.** A joint model diffuses atom
  coordinates, element types **and a per-pair bond matrix** on one E(3)-equivariant
  trunk, so samples decode (RDKit-sanitized) into molecules with double/triple/
  aromatic bonds. The representation round-trips **losslessly on unseen scaffolds**
  (M12 scaffold-cold: **17/17** sanitize+match). **But de-novo samples still
  fragment: 0/102 connected** — scaling 6→52 complexes did not fix it. The decoder
  is correct; producing a *connected* arrangement de novo from a point cloud is the
  failure.
- **BG0 + BG-gate — the pivot.** Diagnosed as architectural, not data, and fixed by
  generating the **graph first** (connected and valence-valid by construction), then
  placing it in 3D. A pocket-conditioned autoregressive graph generator lifts de-novo
  **connected rate 0/102 → 102/102** (96% unique, 93% novel). *Valid is not good:* an
  independent screen reports QED ~0.41, SA ~3.5, and **36% strained/exotic motifs** —
  a chemistry problem, not a connectivity one.
- **C1 (learned 3D) — an honest negative.** A learned, pocket-conditioned placer puts
  the fixed graph in 3D; the mechanism works (bonded ≪ non-bonded, near-zero clashes,
  E(3)-equivariant), but at n=52/CPU **ETKDG beats it on every geometry metric**
  (bonded-in-range 0.998 vs 0.409; RMSD-to-crystal 2.45 vs 3.10 Å). Reported, not
  hidden; ETKDG stays the default 3D path.
- **C2 (chemistry) — measured deltas.** An opt-in strain filter drives the exotic tail
  **36.3% → 0%** with coverage preserved (102/102 valid); a signed-volume parity
  feature distinguishes enantiomers the reflection-invariant EGNN cannot.
- **C3 (benchmark).** A reproducible head-to-head of graph-first vs coordinate-
  diffusion on one scaffold-cold split, scored on the identical de-novo metric family
  + the independent `dti_eval` panel (`docs/experiments/blipgen-benchmark-runs/`).
- **C4 (multimodal BLIP-Gen) — correctness-tested, value GPU-gated.** A new
  `dti_blipgen/` stack (token encoders, token-level fusion, PMC wired **non-inert** —
  the M3-ITC failure not repeated, PMM with an explicit guard that its score is
  **never** read as affinity) passes 12 acceptance tests for the properties the BG0
  audit required. No claim of *better generation* — that needs a GPU convergence run.
- **C5 (integration).** `BlipGenerator` adds opt-in multimodal conditioning via a
  non-inert hook while the **default path stays bit-for-bit pocket-only**; BG9 Pareto
  ranking keeps objective trade-offs explicit. BG5/BG8 are scoped, not built.

Full write-up and the honesty table: `docs/experiments/blipgen-report.md`; scale-up
path: `docs/bg-gate-handoff.md`.

## 4. What the project demonstrates

- A correct, leakage-audited, CPU-reproducible pipeline spanning prediction,
  generation and evaluation, with typed contracts and provenance.
- That careful evaluation **ranks real molecules above generated ones** and
  **catches a bad docking score before it is used** — the honesty machinery works.
- That the generator learned *some* pocket geometry (beats noise; genuine
  conditioning) using an equivariant architecture and two generative families.

## 5. What the project does NOT claim (limitations)

- **No usable de novo generator at this scale.** The connectivity blocker is fixed
  (graph-first: 102/102 connected, with real bond orders — the M10-era "single-bond
  graphs" limitation is superseded), but outputs are small-scale hypotheses: QED ~0.41,
  SA ~3.5, high variance, generalization unproven at n=52. "Valid and connected" is a
  construction guarantee, not drug quality.
- **No affinity.** Docking is a validated geometric proxy, not an engine or a
  search; the PMM match head carries an explicit guard that refuses to be read as
  affinity.
- **Chirality: partial.** The coordinate EGNN is reflection-invariant (enantiomer-
  blind); a signed-volume parity feature (C2, opt-in) distinguishes enantiomers but is
  not yet the default generation path.
- **Multimodal conditioning is correctness-tested, not shown to improve generation.**
  Its value needs a GPU convergence run with larger data; not claimed here.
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
- Per-milestone analyses: `experiments/m{1..12}-report.md`, `experiments/
  bg-gate-report.md`, `experiments/blipgen-report.md`. Architecture + diagrams:
  `architecture/overview.md`. Full test suite: **186 passed**, CPU-only.

## 7. Conclusion

ESP-DTI delivers the *method* it set out to: three correct, decoupled subsystems
that behave honestly under integration — leakage-controlled, uncertainty-aware,
hiding neither invalid molecules nor negative results, and refusing to call a
geometric proxy an affinity. The scientific ceiling here is set by data access,
not by the code, and the report says so plainly. The highest-value outputs are
the negatives: unneeded BLIP components don't help, a plausible docking score
failed its validation gate, a learned 3D placer lost to a classical baseline at this
scale, and generation at this scale beats noise but not real chemistry. The one clear
architectural win — graph-first generation fixing de-novo connectivity (0→102/102) —
is reported with its caveat intact (connected ≠ drug-like). That is the project
working as designed.
