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

**M1 — data engineering + leakage control.** Standardization, splits, and a
leakage auditor, validated on the real DrugBAN Human benchmark (findings:
[`docs/experiments/m1-report.md`](docs/experiments/m1-report.md)). No model code
yet. See [`docs/roadmap.md`](docs/roadmap.md) for milestones and
[`docs/project-specification.md`](docs/project-specification.md) for scope.

Run the M1 pipeline on a DTI CSV (SMILES/sequence/label columns):

```bash
python scripts/run_m1.py --input data/raw/human.csv --name human --cross-domain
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
pip install -e .            # core only: numpy, pandas, pyyaml (no CUDA)
python scripts/show_env.py  # print detected compute environment
python -m pytest -q         # CPU test suite (passes without torch/rdkit)
```

For the ML stack (torch CPU wheel, RDKit, etc.) see
[`docs/cpu-setup.md`](docs/cpu-setup.md). Install `.[ml-cpu]` for CPU ML,
`.[gpu]` on GPU hardware.

## Layout

```
configs/      default.yaml + size profiles (smoke/tiny/small/base/large)
data/         raw/ processed/ manifests/ splits/  (bytes untracked; manifests versioned)
docs/         specification, research, datasets, architecture (+ ADRs), experiments
src/esp_dti/  common/ molecular/ protein/ datasets/ dti_blip/ dti_gen/ evaluation/ integration/
tests/        CPU-first unit tests
scripts/      operational scripts
```

## Reference baseline

ESP-DTI-BLIP reproduces (M2): Wu, Lv, Zhang, Cui, *"Generalizable Drug-Target
Interaction Prediction via ESM-2 Representations and Progressive Contrastive
Curriculum Learning"*, AAAI-26. See
[`docs/research/literature-review.md`](docs/research/literature-review.md).
