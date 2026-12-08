# ESP-DTI

Integrated computational drug-discovery framework with three independently
trainable systems over shared infrastructure:

- **ESP-DTI-BLIP** — drug–target interaction (DTI) prediction: dual encoders,
  CLIP-style contrastive alignment, a progressive curriculum, and (as an
  extension) BLIP-style pair-specific cross-attention + interaction matching.
- **ESP-DTI-Gen** — target-conditioned 3D molecular generation from a protein
  binding pocket.
- **ESP-DTI-Eval** — independent computational evaluation, assessment and
  ranking of generated candidates.

> ESP-DTI produces **computational hypotheses for further investigation, not
> experimentally validated drugs.** Docking scores are not measured affinities;
> predicted ADMET is not a safety result; a stable MD trajectory is not proof of
> binding.

## Status

**Complete through M12 + BG0/BG-gate + the C1–C5 BLIP-Gen build (CPU).** All three
subsystems are built, integrated, and evidenced; the full test suite (186 tests)
passes CPU-only. Honest headline: this is a correct, leakage-controlled, reproducible
*method* — not a usable drug designer. Corpus scale, a real docking engine, and
external validation are gated on blocked data hosts/tools, not on the code.

**BG-gate — the connectivity fix.** The M11/M12 coordinate-diffusion generator
produced **0/102** connected molecules de novo on a scaffold-cold held-out split
(the representation round-trips losslessly — 17/17 — but de-novo samples fragment).
BG0 diagnosed this as architectural, and the graph-first pivot fixes it: a
pocket-conditioned **autoregressive graph generator** ([`graph_gen.py`](src/esp_dti/dti_gen/graph_gen.py))
builds molecules **connected and valence-valid by construction**, lifting de-novo
connected rate to **102/102** (96% unique, 93% novel). Valid is not good: an
independent screen reports QED ~0.41, SA ~3.5, and **36% strained/exotic motifs** —
a chemistry-constraint problem, not a connectivity one. The loop closes to
a real 3D molecule (`sample_3d`: ETKDGv3+MMFF conformer placed at the pocket centroid
— placement, not docking; 14/17 held-out pockets embed). See
[`docs/experiments/bg-gate-report.md`](docs/experiments/bg-gate-report.md) and the
[BG-gate → BLIP-Gen handoff](docs/bg-gate-handoff.md) (what's proven, what's gated on
GPU/data, scale-up commands).

**BLIP-Gen build (C1–C5).** Extending the connectivity fix toward the BG0 stack, with
the honesty line drawn at *what CPU can evidence*. **Real CPU evidence:** the
strained/exotic tail is driven **36.3% → 0%** by an opt-in strain filter (C2/BG7); a
signed-volume parity feature distinguishes enantiomers the reflection-invariant EGNN
cannot (C2); a learned pocket-conditioned 3D placer works mechanically but is
**beaten by ETKDG at this scale** — an honest negative, ETKDG stays the default
(C1/BG6); and a reproducible head-to-head benchmark harness scores graph-first vs
coordinate-diffusion on one cold split (C3). **Correctness-tested, value GPU-gated:**
the multimodal stack `dti_blipgen/` (token encoders, fusion, PMC wired *non-inert*,
PMM with an explicit no-affinity guard) passes 12 acceptance tests for the properties
the audit required, but any claim of *better generation* needs a GPU convergence run
and is not made (C4/BG1–BG4). Integration keeps the default path bit-for-bit
pocket-only and adds opt-in multimodal conditioning + Pareto multi-objective ranking
(C5/BG9/BG12). Full write-up:
[`docs/experiments/blipgen-report.md`](docs/experiments/blipgen-report.md).

**M11 — bond-aware generation.** Connectivity is now a generated variable: the
generator jointly diffuses atom coordinates, element types **and a per-pair bond
matrix** on one E(3)-equivariant trunk, so a sample decodes (via RDKit
sanitization) into a real molecule with double/triple/aromatic bonds — not a
single-bond skeleton. The bond representation is lossless (6/6 real drugs
round-trip exactly); a valence-aware decoder lifts sampled validity to 0.97, 58%
carrying a real multi-bond. Validity is not quality: QED/SA stay poor at n=6, and
exact bond-graph recovery is weak — both reported, not hidden. There is a
shareable interactive demo in [`docs/demo/`](docs/demo/).

Read these to assess the project:

- [`docs/REPORT.md`](docs/REPORT.md) — research report (methods, results, limits).
- [`docs/evidence-ledger.md`](docs/evidence-ledger.md) — every claim → its evidence.
- [`docs/model-cards.md`](docs/model-cards.md) — per-subsystem cards.
- [`docs/reproduction.md`](docs/reproduction.md) — how to run everything.
- [`docs/roadmap.md`](docs/roadmap.md) · per-milestone: `docs/experiments/m{1..9}-report.md`.
- [`docs/next-phase-plan.md`](docs/next-phase-plan.md) — forward plan for stronger prediction + usable generation (with GPUs/data).

Run the whole generate→evaluate stack on synthetic data in seconds (no download):

```bash
python -I scripts/demo.py
```

## Design invariants

1. **One codebase runs on CPU and GPU.** Core imports never require torch/CUDA;
   GPU changes scale and speed, never whether a feature exists.
2. **No bare `.cuda()`** — all device placement goes through
   `esp_dti.common.device`.
3. **Data integrity gates every result** — leakage control and honest negative
   handling come before any model claim.
4. **Scientific correctness before architectural complexity.**

## Quick start (CPU-only)

```bash
pip install -e ".[ml-cpu]"  # CPU ML stack: numpy, torch (CPU), rdkit, transformers, scipy
python scripts/show_env.py  # print detected compute environment
python -m pytest -q         # full suite: 155 passed (CPU-only)
```

For the ML stack (torch CPU wheel, RDKit, etc.) see
[`docs/cpu-setup.md`](docs/cpu-setup.md). Install `.[ml-cpu]` for CPU ML,
`.[gpu]` on GPU hardware.

## Layout

```
configs/      default.yaml + size profiles (smoke/tiny/small/base/large)
data/         raw/ processed/ manifests/ splits/  (bytes untracked; manifests versioned)
docs/         specification, research, datasets, architecture (+ ADRs), experiments
src/esp_dti/  common/ molecular/ protein/ datasets/ structural/ dti_blip/ dti_gen/
              dti_eval/ (evaluator) pipeline.py (M8 workflow) integration/ (typed contracts)
tests/        CPU-first unit tests (120)
scripts/      run_m1..run_m9 drivers + demo.py (self-contained)
```

## Reference baseline

ESP-DTI-BLIP reproduces (M2): Wu, Lv, Zhang, Cui, *"Generalizable Drug-Target
Interaction Prediction via ESM-2 Representations and Progressive Contrastive
Curriculum Learning"*, AAAI-26. See
[`docs/research/literature-review.md`](docs/research/literature-review.md).
