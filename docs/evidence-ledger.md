# ESP-DTI Evidence Ledger

Every important claim this project makes, mapped to the evidence that supports
(or tempers) it. This is the M9 exit artifact: *every important claim has
supporting evidence*. Evidence types: **test** (automated, in `tests/`), **run**
(reproducible artifact under `docs/experiments/*/`), **report** (written
analysis). Claims are stated as they are actually supported — including the
honest negatives and the data-scale ceiling.

Standing caveat (applies throughout the structural track, M4–M9): all structural
work runs in a **6-complex memorization regime**. Corpus-scale training is gated
on blocked data hosts, not on the code — every driver consumes any directory of
M4 examples. Claims below are scoped accordingly.

## Data & prediction (M1–M3)

| # | Claim | Support | Evidence |
|---|---|---|---|
| 1 | Data/eval partitions are reproducible and leakage-audited; 2 certified-clean cold protocols exist | holds | report `m1`; frozen manifests; leakage-auditor **tests** |
| 2 | ESP-DTI baseline re-implemented (architecture + loss + PSS curriculum); 6 paper-vs-code discrepancies documented | holds | report `m2`; **tests**; CPU smoke + `human/{random,cold}` **runs** |
| 3 | ESM-2 encoder helps discrimination (~+0.03 AUROC) over the simple encoder | holds (small) | report `m3`; ablation **run** (3 seeds, cluster-cold) |
| 4 | Contrastive ITC is architecturally inert here; curriculum and cross-attention do not help; plain MLP best for discrimination | holds (negative) | report `m3`; ablation **run** + **tests** |
| 5 | ITM matching aids calibration (not discrimination); MC-dropout uncertainty is informative | holds | report `m3`; calibration/uncertainty **run** + **tests** |
| 6 | The reference repo's splits leak (homology/scaffold) relative to M1 certified-clean splits | holds | report `m3`; re-audit **run** |

## Structural generation (M4–M6)

| # | Claim | Support | Evidence |
|---|---|---|---|
| 7 | Structural pipeline parse→prep→pocket→quality→cluster-cold-split→manifest works on synthetic fixtures + 6 real RCSB complexes; covalent ligand flagged; leakage audit clean | holds | report `m4`; **tests** (synthetic) + RCSB **run** |
| 8 | The pocket-conditioned denoiser is **E(3)-equivariant** (coords equivariant, features invariant) to 1e-4 | holds (proved by test) | **test** `test_denoiser_rotation_equivariance` |
| 9 | Reconstruction RMSD is monotonic in noise level (flow 0.64/1.85/3.10 Å; diffusion 1.19/2.93/4.30 Å) — the denoiser learned real ligand geometry | holds | reports `m5`,`m6`; **runs** `m5`,`m6` |
| 10 | Flow matching reconstructs tighter than DDPM at every noise level on the same network | holds | report `m6`; **run** `m6` (head-to-head) |
| 11 | Valence-aware decoder raises connectivity validity 0% → 100% (bond orders **not** perceived — single-bond graphs) | holds (scoped) | report `m6`; **run** `m6`; **test** `test_valence_decoder_beats_perception...` |
| 12 | Genuine pocket conditioning: denoising under the correct pocket beats a wrong one (self<cross RMSD both methods; correct pocket best 4/6) | holds (modest) | report `m6`; **run** `m6` (noise-fixed counterfactual) |
| 13 | The model is reflection-invariant → cannot distinguish enantiomers (a real limitation, not a bug) | holds (negative) | **test** `test_denoiser_is_reflection_invariant...` |

## Independent evaluation & integration (M7–M8)

| # | Claim | Support | Evidence |
|---|---|---|---|
| 14 | ESP-DTI-Eval is independent of the generator (no shared parameters/data) | holds (by construction) | `dti_eval` package; report `m7` |
| 15 | Chemical validity, QED, PAINS, descriptors, Ertl SA, named ADMET rules are computed correctly | holds | report `m7`; **tests** (aspirin panel, PAINS quinone, SA range) |
| 16 | Docking must be **validated before ranking**: the naive contact proxy failed native-pose recognition (0/6); the LJ proxy passes (6/6, mean frac-below 1.0) | holds | report `m7`; **run** `m7`; **tests** (validate_proxy, native>displaced) |
| 17 | Ranking hides nothing: invalid candidates kept and placed last; docking weight redistributed for pose-free candidates | holds | report `m7`; **tests** (keeps-invalid-last, weight redistribution) |
| 18 | Integrated pipeline ranks the native ligand #1 and generated candidates below it, for the right reasons (generated SA 5.7–8.8, docking 2.1→−1.6 vs native 2.33/7.58) | holds | report `m8`; **run** `m8` |
| 19 | Invalid generated candidates and decode failures are carried through as flagged records, never dropped; provenance (git/versions/seed/config) recorded | holds | report `m8`; **tests** `test_pipeline_keeps_invalid...` |

## Consolidated evidence (M9)

| # | Claim | Support | Evidence |
|---|---|---|---|
| 20 | The trained generator beats a random-cloud null on every quality axis (docking 0.19 vs −1.61; QED 0.40 vs 0.34; SA 5.39 vs 6.40) but is far below real ligands (docking 6.99) | holds (both halves) | report `m9`; **run** `m9` (baselines); **test** (baseline plugs in) |
| 21 | Generalization is **inconclusive at n=6**: held-out reconstruction (2.89 Å) ≈ training (3.06 Å), within per-pocket spread and sign-flipping across folds — neither generalization nor overfitting is claimed | holds (honest "unanswerable") | report `m9`; **run** `m9` (LOO) |
| 22 | CPU performance characterized (0.18 s/epoch, 0.87 s/sample, 0.003 s/eval); GPU would change speed/scale only | holds | report `m9`; **run** `m9` (perf) |
| 23 | De novo sampling is high-variance (mean docking std 1.68 vs mean 0.19) → sample-and-rank, don't trust one draw | holds | report `m9`; **run** `m9` (uncertainty) |
| 24 | External validation is not possible here (external data gated); stated as a known gap | holds (honest gap) | report `m9` |

## What is explicitly NOT claimed

- No affinity prediction (docking is a validated geometric proxy, not an engine).
- No usable de novo generator (6-complex memorization regime; single-bond graphs).
- No chirality handling (reflection-invariant network).
- No clinical/biological efficacy — outputs are computational hypotheses.
