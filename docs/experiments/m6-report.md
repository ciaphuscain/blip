# M6 — Improved Conditional Generation + Pocket-Conditioning Evidence: Report

Status: complete (CPU). M6 improves the M5 generative baseline along three axes
and, critically, produces **direct evidence that the model conditions on the
pocket**. The exit criteria — *improvements supported by evidence; genuine
pocket conditioning shown* — are met, with the standing data-scale caveat stated
up front.

**Honesty up front.** Still the **6-complex memorization regime** (all the real
structural data M4 ingested here). So "improvements" are measured on the data we
have — reconstruction of training-pocket ligands and a controlled pocket-swap
counterfactual — not on held-out de novo generation, which needs a real corpus
(PDBbind/CrossDocked, thousands of pockets) gated on blocked data hosts, not on
this code. Both drivers (`run_m5.py`, `run_m6.py`) consume any directory of M4
examples, so scale is a data question. Nothing below is tuned to flatter; the
negative/partial results (conditioning gap modest, bond orders not perceived)
are reported as-is.

## What M6 adds (`esp_dti.dti_gen`)

- `flow.py` — **conditional flow matching / rectified flow** built on the *same*
  E(3)-equivariant network, reused as a velocity field. Straight-line path
  `z_t = (1−t)·noise + t·data`, target velocity `data − noise`, Euler-ODE
  sampling. This lets us compare two generative formulations with architecture
  and data held fixed.
- `size_prior.py` — an empirical `p(n_ligand | pocket)` so sampling is
  self-contained (M5 was *told* the atom count). A least-squares line in pocket
  size + residual spread; illustrative at n=6, with its fit statistics reported.
- `represent.decode_to_mol_valence` — a **valence-aware decoder**: propose bonds
  by covalent-radius distance, add them shortest-first under per-element max
  valence, keep the largest connected fragment, sanitize. Guarantees a
  valence-legal graph. (Bond *orders* are not perceived — see limitations.)
- `generate.py` — `GenConfig.method ∈ {diffusion, flow}` selects the formulation
  behind one `Generator`; `sample(..., use_size_prior=True)` draws the atom
  count; `reconstruct_cross(lig, pocket)` denoises one ligand under another's
  pocket (the counterfactual primitive).
- `eval_gen.py` — reports validity under **both** decoders side-by-side.
- `scripts/run_m6.py` — the M6 driver (reads PDB/SDF as data; run with `-I`).

All CPU; GPU would only change speed and feasible scale.

## Results (6 RCSB pockets, 300 epochs, T=100, seed 42)

### 1. Chemical validity — the M5 gap, closed (with a caveat)

| Decoder | Validity rate (24 de novo samples) |
|---|---|
| M5 geometry perception (`rdDetermineBonds`) | **0.00** |
| M6 valence-aware (`decode_to_mol_valence`) | **1.00** |

The M5 report's open problem — 0% sanitizable output — is resolved: every
generated point cloud now yields a sanitizable molecular graph. **Caveat, stated
plainly:** the valence decoder assigns **single bonds only** and keeps the
largest connected fragment, so it certifies *connectivity validity* (a
valence-legal graph), not correct bond orders or aromaticity. Benzene geometry
decodes to a cyclohexane *graph*. This is an honest, measurable improvement in
the right unit — a chemically legal molecule — not a claim of bond-order
correctness. Perceiving orders from noisy generated geometry is future work.

### 2. Diffusion vs. flow matching (same net, same data)

Reconstruction RMSD (Å) — noise a known ligand to `start_t`, denoise, compare to
the true pose (lower is better):

| start_t / T | diffusion | flow |
|---|---|---|
| 10 / 100 | 1.19 | **0.64** |
| 30 / 100 | 2.93 | **1.85** |
| 50 / 100 | 4.30 | **3.10** |

**Flow matching reconstructs tighter at every noise level.** Geometry quality on
de novo samples is a wash-to-slight-trade: both reach 1.00 pocket containment;
diffusion packs marginally more physically (clash rate 0.015 vs. flow 0.066,
bonded-NN fraction 0.55 vs. 0.39). Training losses are *not* comparable across
methods (noise-regression vs. velocity-regression objectives), which is exactly
why the comparison is made on reconstruction RMSD and sample geometry, not loss.
Takeaway on this data: the straight-line flow is the better denoiser/recoverer;
diffusion's ancestral noise gives slightly cleaner spacing.

### 3. Genuine pocket conditioning (the exit criterion)

The controlled test: noise each ligand to `start_t = 60/100`, then denoise it
under **every** pocket with the **noise held fixed** (same seed). Only the
conditioning pocket changes, so any RMSD difference is caused by the pocket.

| Method | self RMSD (correct pocket) | cross RMSD (wrong pocket) | gap | correct-pocket-is-best |
|---|---|---|---|---|
| diffusion | 4.87 | 5.26 | **−0.39** | **4/6** |
| flow | 3.77 | 4.38 | **−0.62** | **4/6** |

For both formulations, denoising under the **correct** pocket recovers the
ligand better than under a **wrong** one, and for 4 of 6 ligands the correct
pocket is the single best of all six. **This is direct evidence the output
depends on the pocket** — the M6 exit criterion.

Reported honestly: the gap is **modest** and correct-best is **0.67, not 1.0**.
Two ligands reconstruct best under some other pocket. Expected at this scale:
several of these pockets are geometrically similar (two kinase ATP sites among
them), and at `start_t = 60` the initialization still carries some of the true
ligand, so a similar wrong pocket can win. The signal is consistent in direction
across both methods and both aggregate measures; it is evidence of conditioning,
not a claim of strong pocket selectivity.

### Size prior (fit on the 6 complexes)

`n_ligand ≈ 0.135·n_pocket − 31.3`, residual σ ≈ 4.9, observed counts
{16…37}. Weak positive pocket-size→ligand-size trend, as chemistry suggests;
with 6 points this is illustrative and labeled as such. It makes sampling
self-contained (no externally supplied atom count).

Artifacts: `docs/experiments/m6-runs/rcsb-demo.json` (both methods: training
tail, reconstruction curves, per-pocket + overall eval under both decoders, the
full 6×6 counterfactual RMSD matrix, size-prior fit).

## Correctness: stereochemistry limitation (unit-tested, not a bug)

The EGNN consumes only interatomic **distances**, so an improper rotation
(reflection, det = −1) is handled exactly like a proper rotation:
`f(Mx) = M f(x)` with features unchanged — verified to 1e-4
(`test_denoiser_is_reflection_invariant_cannot_distinguish_enantiomers`).
**Consequence:** the model is blind to chirality — it cannot distinguish a
molecule from its mirror image. This is a known property of distance-only
E(3)-equivariant nets and a genuine limitation for drug design (enantiomers can
differ pharmacologically). Fixing it needs chirality-aware features (signed
volumes / cross products, i.e. SE(3)- not E(3)-equivariance) — future work. We
assert it in a test so it is documented, not silently wrong.

## Honest limitations

1. **Data scale** — 6 complexes, memorization regime. The improvements are
   measured on reconstruction + a within-set counterfactual, not held-out
   generation. Corpus scale is gated on blocked data hosts.
2. **Bond orders not perceived** — validity is connectivity-level (single-bond
   graphs); aromaticity/orders are not recovered from geometry.
3. **Conditioning is modest** — real but small (0.67 correct-best); strong
   pocket selectivity is unproven and likely needs scale + a richer pocket
   encoder.
4. **No chirality** — reflection-invariant by construction (above).
5. **Simplified diffusion frame** carried over from M5 (fixed pocket frame, not
   zero-CoM EDM; type one-hots as plain Gaussians).

## Tests

`tests/test_gen_m6.py` — 9 tests: flow loss/finite-sampling, flow Generator
train+reconstruct, unknown-method rejection, **reflection/enantiomer invariance**,
size-prior fit/sample (+ degenerate single-example), valence decoder beats
perception on jittered geometry + survives degenerate input, and the
counterfactual `reconstruct_cross` plumbing. Full suite: **99 passed**.

## Handoff to M7 / M8

- Scale to a real pocket corpus; re-run reconstruction + conditioning on
  leakage-controlled (M4) held-out pockets, and add validity/uniqueness/novelty
  once bond orders are modeled.
- M7 (ESP-DTI-Eval) evaluates *these* generated molecules independently
  (chemistry, ADMET, synthetic accessibility, a validated docking protocol);
  it shares no parameters with the generator.
