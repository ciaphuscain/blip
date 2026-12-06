# M5 — Target-Conditioned 3D Generation Baseline: Report

Status: complete (CPU). M5 builds the first ESP-DTI-Gen model: an E(3)-equivariant,
pocket-conditioned diffusion model over ligand atom coordinates and types, with
training, sampling, reconstruction, and structural evaluation. The exit criterion
— *the model produces measurable, evaluated 3D structures* — is met.

**Honesty up front.** This is trained on **6 complexes** (all the real structural
data M4 ingested here). That is 2–3 orders of magnitude too little to learn
chemistry, so this is a *pipeline + architecture validation in the memorization
regime*, not a usable generator. Every number below is reported with that caveat;
nothing is tuned to flatter.

## What M5 delivers (`esp_dti.dti_gen`)

- `represent.py` — ligand/pocket → tensors in a pocket-centered frame (heavy-atom
  type vocab + coords), padding/masking, and `decode_to_mol` (perceive bonds from
  generated geometry → RDKit validity).
- `egnn.py` — E(3)-equivariant graph net (Satorras et al.): equivariant coordinate
  updates, invariant feature updates, a `movable` mask so pocket context atoms stay
  fixed while ligand atoms move. **Equivariance is unit-tested.**
- `diffusion.py` — cosine-schedule DDPM over `[coords, type one-hot]`; a
  pocket-conditioned EGNN denoiser (pocket = fixed context nodes; timestep
  embedding). Stabilized sampling: coordinates normalized to ~unit variance and
  x0-clamped (DDPM thresholding).
- `generate.py` — `Generator` (train / sample / reconstruct) with K-nearest pocket
  context capping for CPU speed; the generative formulation sits behind this one
  interface (M6 can swap in flow-matching/autoregressive).
- `eval_gen.py` — validity, clash rate, bonded-neighbour fraction, pocket
  containment, reconstruction RMSD.
- `scripts/run_m5.py` — driver (reads PDB/SDF as data; run with `-I`).

All CPU; GPU would only change speed and feasible size.

## Correctness: E(3)-equivariance (unit-tested)

For a random rotation R and translation t, the network satisfies
`f(Rx + t) = R f(x) + t` for coordinates and leaves scalar features unchanged —
verified to 1e-4 for both the EGNN and the full pocket-conditioned denoiser
(`tests/test_gen_m5.py`). This is the property that lets the model generalize over
pose without data augmentation.

## Results (6 RCSB pockets, 400 epochs, T=100, seed 42)

Training converges: loss 22.3 → **0.48**.

### Reconstruction vs. noise level (the key learning signal)

Noise a known ligand to `t` then denoise; RMSD to the original pose:

| start t / T | mean RMSD (Å) |
|---|---|
| 10 / 100 | **1.15** |
| 30 / 100 | 2.92 |
| 50 / 100 | 4.34 |

The **monotonic** curve — tight ~1 Å recovery from light noise, graceful
degradation as noise grows — is direct evidence the equivariant denoiser learned
real ligand geometry in real pockets, not noise. (These are training pockets, so
this measures fit/denoising capacity, not generalization.)

### De novo sampling (from pure noise, 24 samples)

| Metric | Value | Reading |
|---|---|---|
| pocket containment | **0.997** | conditioning works — atoms land in the pocket |
| mean clash rate | 0.018 | few severely overlapping atoms |
| mean bonded-NN fraction | 0.49 | ~half of nearest-neighbour gaps are bond-length |
| mean min pair dist | 0.54 Å | some atoms still too close |
| RDKit validity rate | **0.00** | perceived molecules do not sanitize |

The model places atoms in the right region with roughly physical spacing, but the
clouds do not form chemically valid molecules. This is expected: 6 training
examples, and the model has **no explicit valence/bonding constraint** — it
diffuses positions and types independently. Making outputs valid-by-construction
(bond/valence modelling, or a validity-projection decoder) is M6 work.

Artifacts: `docs/experiments/m5-runs/rcsb-demo.json` (per-pocket metrics, the
reconstruction curve, training tail).

## Honest limitations

1. **Data scale.** 6 complexes → memorization regime. No held-out generation
   claim is possible; reconstruction is on training pockets. A real model needs
   PDBbind/CrossDocked/MOAD (thousands of pockets), gated on the blocked data
   hosts, not on this code — `run_m5.py` consumes any directory of M4 examples.
2. **Validity not enforced.** Positions + types are diffused jointly but bonds are
   only *perceived* post-hoc, so 0% sanitizable output is unsurprising. M6:
   bond/valence modelling or a reconstruction step that guarantees validity.
3. **Simplified diffusion.** Coordinates are diffused in the fixed pocket frame
   (not the zero-CoM subspace of canonical EDM), and type one-hots as plain
   Gaussians (no EDM feature scaling). Documented trade-offs for a small baseline.
4. **Atom count is given, not generated.** Sampling conditions on the number of
   atoms (taken from the reference for this demo); a size prior is M6.
5. **Pocket context capped** to the 64 nearest atoms for CPU speed; a larger or
   hierarchical pocket encoder is a GPU-era upgrade.
6. **No docking/energetic evaluation** here (that is the M7 evaluator's job);
   M5 evaluation is geometric/validity only.

## Tests

`tests/test_gen_m5.py` — 10 tests: representation (pad/mask, decode), **E(3)
rotation-equivariance of the EGNN and the denoiser**, cosine schedule, diffusion
loss + stabilized finite sampling, Generator train/sample/reconstruct, and eval
(clash detection, containment bounds, aggregation). Full suite: **90 passed**.

## Handoff to M6

- Scale to a real pocket corpus once reachable; report held-out (leakage-controlled,
  M4 splits) generation, not training-pocket reconstruction.
- Enforce chemical validity (bond/valence modelling or valid-by-construction
  decoding); then validity/uniqueness/novelty become meaningful.
- Compare diffusion vs. flow-matching behind the `Generator` interface; add a size
  prior; stronger pocket conditioning.
- Equivariance + stereochemistry stress tests; genuine pocket-conditioning
  evidence (does changing the pocket change the output).
