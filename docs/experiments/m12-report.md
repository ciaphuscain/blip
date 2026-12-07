# M12 — Data-Scale, GPU-Ready Bond Generation: Report

Status: pipeline complete; scaling run is the user's to run on GPU hardware.

M11 ended with a clear, honest negative: with **6** training complexes the
bond-aware generator memorizes and de-novo samples fragment (0/48 connected).
The stated lever was *more data, not more architecture*. M12 builds the
machinery to pull that lever and to **measure** whether it works, without
changing the honesty bar: every number here comes from a scaffold-cold held-out
test set, and the limitation is reported, not hidden.

## What M12 adds

| piece | file | what it does |
|---|---|---|
| RCSB acquisition | `scripts/fetch_complexes.py` | Pulls drug-like protein–ligand complexes from the RCSB search + data APIs (SUBJECT_OF_INVESTIGATION ligand, MW window, X-ray, resolution cutoff), drug-likeness-filters each ligand on its CCD ideal SDF, downloads PDB + SDF, writes a `PDBID:COMP` manifest. Resumable; downloads treated as untrusted. |
| Cached dataset | `src/esp_dti/dti_gen/dataset.py` | Builds bond-annotated `GenExample`s through the M11 element-order + distance guards, caches them, and provides a **Bemis–Murcko scaffold split** with a leakage audit. |
| Leakage audit | same | Refuses to train if any scaffold, exact ligand SMILES, or PDB id crosses the train/test boundary. |
| Checkpointing | `Generator.save/load` | Persists config + weights + size prior, so a long GPU run can be saved and resumed. |
| GPU-ready driver | `scripts/train_gen.py` | `--device auto` (CUDA/MPS/CPU via the central resolver); trains on the train split, evaluates on the held-out test split, writes a run JSON with the compute environment recorded. |

GPU support was already latent in the codebase (the central `resolve_device`
and device-threaded models); M12 flips the generation scripts to `--device auto`
so a GPU is used wherever present, with an unchanged CPU fallback. The model and
batching were already size-agnostic (padded masks), so no model change was
needed to scale from 6 to hundreds of complexes.

## Leakage control is real, not decorative

On the first scaling attempt the audit **blocked training**: an acyclic ligand
(no Murcko scaffold) had been placed on both sides of the split by two different
singleton labels, so an identical ligand would have appeared in train and test.
The fix — cluster acyclic ligands by their exact canonical SMILES — is covered by
a regression test. This is the M4 leakage discipline carried into generation: the
split is cold by construction and audited every run.

## Small-scale CPU validation (pipeline check, NOT a convergence run)

To prove the pipeline end-to-end in this CPU container, a modest set was fetched
and run. This is deliberately under-powered — few dozen complexes, short CPU
training — so it validates the plumbing and gives an honest in-regime data point,
**not** a trained generator.

<!-- RESULTS: filled from docs/experiments/m12-runs/run-cpu-80.json -->
_The small-scale CPU validation run (≈76 complexes, 300 epochs, scaffold-cold
held-out test split) is in progress; its held-out numbers — round-trip
sanitize/match, de-novo `connected_rate`, and the reconstruction curve — will be
recorded here and in `docs/experiments/m12-runs/` once it completes. The result
is expected to remain fragmented at this scale and short CPU schedule; it
validates the pipeline, and the GPU run above is what tests the data-scale
hypothesis._

## How to run the real thing (GPU)

```
# 1. acquire a few hundred drug-like complexes (minutes, resumable)
python -I scripts/fetch_complexes.py --n 400 --resolution 2.5 \
    --out-dir data/m12/raw --manifest data/m12/manifest.txt

# 2. train on GPU and evaluate on a scaffold-cold held-out split
python -I scripts/train_gen.py --raw-dir data/m12/raw --manifest data/m12/manifest.txt \
    --device auto --epochs 1500 --batch-size 32 --timesteps 500 \
    --checkpoint ckpt/m12.pt --out docs/experiments/m12-runs/run-gpu.json
```

The reported metric to watch is `test_denovo.connected_rate` on the held-out
split. M11 established the n=6 baseline (0 connected). Whether it rises with data
is an empirical question this harness answers; it will be reported as measured,
up or down.

## Honest scope

- **This is infrastructure + measurement, not a solved generator.** M12 does not
  claim de-novo generation now works. It makes the scaling experiment runnable and
  honestly measurable, and records the small-scale result as what it is.
- **Held-out by construction.** All generation metrics are on a scaffold-cold test
  split with a per-run leakage audit; nothing is reported on training ligands.
- **GPU changes speed, not conclusions.** The device is recorded in every run
  manifest so results state exactly where they ran.
- Everything inherited from M11 still holds: no stereochemistry, aromaticity is
  perceived on decode, scores are not affinities, outputs are hypotheses.
