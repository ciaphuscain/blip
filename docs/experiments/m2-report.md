# M2 — ESP-DTI Baseline Reproduction: Report

Status: complete (CPU). Reproduces the ESP-DTI baseline of Wu et al., AAAI-26
("Generalizable DTI Prediction via ESM-2 Representations and Progressive
Contrastive Curriculum Learning") — specifically the released reference code
(`github.com/qianwindfeng/ESP-DTI`), which is treated as ground truth where it
diverges from the paper text.

## What M2 delivers

- `esp_dti.dti_blip.featurize` — precomputed drug and protein features:
  - **Drug (512):** Morgan (radius 2, 256 bits) ∥ MACCS (167) ∥ 12 RDKit
    descriptors (per-molecule normalized, as the reference does), padded to 512.
  - **Protein (512):** pluggable backend —
    - `esm`: ESM-2 residue embeddings, mean-pooled then **truncated** to 512
      (the reference truncates; it is not a learned projection), via
      `esp_dti.protein.esm_embed` with an on-disk cache;
    - `simple`: the reference's own ESM-fallback (AA composition + 4 ratios +
      low-variance seeded noise) — offline, weak signal, for CPU smoke.
- `esp_dti.dti_blip.model` — `ESPDTIModel`: two `ModalityProjector`s
  (Linear→BN→ReLU→Linear→L2-norm), a learnable CLIP temperature, a classifier
  MLP (512→256→128→2). Forward returns logits, the CLIP similarity matrix, and
  both projected embeddings.
- `esp_dti.dti_blip.curriculum` — `ProgressiveSampleManager` (PSS): hard-first
  confidence curriculum that prunes easy (high-confidence) samples and recalls
  them when the pool shrinks past a floor.
- `esp_dti.dti_blip.data` — feature-matrix builder with **train-only**
  standardization; loads both the reference index-CSV layout and M1 frames.
- `esp_dti.dti_blip.train` — trainer with the combined loss, AUROC/AUPRC/F1/MCC
  metrics, and a JSON run manifest.
- `scripts/run_m2.py` — CPU-first driver (defaults to the offline backend).

## Recovered training objective (code is ground truth)

Per optimization step:

```
total = CE(logits, y) + λ_clip · InfoNCE(similarity)
```

and, once the curriculum pool has shrunk to ≤ `min_remaining_ratio` (0.5) of the
training set, an extra easy-sample term is added each step:

```
total += λ_easy · CE(easy_logits, easy_y)
```

with `λ_clip = λ_easy = 0.5`. `InfoNCE(similarity)` is the **diagonal symmetric**
CLIP loss (drug↔protein over the batch, no interaction labels), matching the
paper's Eq. 6; it returns 0 for a degenerate batch (< 2 samples).

Recovered PSS defaults: `initial_threshold 0.9`, `threshold_decay 0.1`,
`min_threshold 0.6`, `min_remaining_ratio 0.5`, `target_recall_ratio 0.7`.
Confidence = softmax probability of the **true** class.

## Paper-vs-code discrepancies (documented, not silently "fixed")

| # | Paper (text / Fig. 1) | Released code (what we reproduced) |
|---|---|---|
| D1 | A self-attention + FFN transformer block on top of ESM-2 | **No such block.** ESM-2 is mean-pooled then truncated during feature extraction; the trainable model never sees residue-level features. |
| D2 | Cross-attention between modalities | Present but **commented out** in the reference → deferred to M3 (`use_cross_attention` flag), not part of the M2 baseline. |
| D3 | ESM features "projected" to the model width | **Truncation**, not a learned projection (`emb[:512]`). Reproduced as-is. |
| D4 | PSS confidence threshold floor of 0.5 | Code floor is **0.6** (`min_threshold`). Reproduced the code value. |
| D5 | — | Reference keys its feature/ESM cache on Python `hash()` (randomized per process, no `PYTHONHASHSEED`) → **non-reproducible**. We use a stable sha1 seed. |
| D6 | — | Reference standardizes features **per split**. We fit the standardizer on **train only** (correct; leakage-safe). Documented as a deliberate deviation. |

Questionable-but-faithful choice kept for fidelity and flagged: the 12 RDKit
descriptors are **per-molecule** normalized (mixing unlike quantities — MolWt vs.
logP vs. ring counts — into one z-score group). This is what the reference does;
it is noted here as a weak design choice to revisit in M3.

## Results (CPU, `simple` backend, seed 42)

Reference dataset: `human/random` and `human/cold` (index-CSV layout), full
train (5,383 pairs), 12 epochs, batch 64, PSS on. Runtime ≈ 19 s/run on 4 vCPU.

| Split | Accuracy | F1 | MCC | AUROC | AUPRC |
|---|---|---|---|---|---|
| **random** | 0.921 | 0.919 | 0.843 | **0.977** | 0.980 |
| **cold** (unseen drugs+targets) | 0.790 | 0.697 | 0.546 | **0.848** | 0.754 |

Generalization gap random→cold: **AUROC −0.13, AUPRC −0.23, MCC −0.30**.

The PSS curriculum engages as designed: the training pool drops from 100% to the
70% recall floor at epoch 2 and holds there, with the easy-CE term active from
that point.

Manifests: `docs/experiments/m2-runs/human-random-full/run_manifest.json`,
`docs/experiments/m2-runs/human-cold-full/run_manifest.json`.

## Honest reproduction assessment

**What is faithfully reproduced:** the architecture, the exact loss combination
and weights, the PSS algorithm and its recovered hyperparameters, the feature
construction, and the metric suite.

**What is NOT a strict reproduction of the paper's headline numbers — and why:**

1. **Protein backend.** These numbers use the offline `simple` backend, **not**
   ESM-2. ESM-2 weights could not be fetched in this environment: fair-esm's
   host (`dl.fbaipublicfiles.com`) is blocked (403 at the egress proxy). The
   `esm` backend is implemented against HuggingFace (reachable) and is the path
   for a real run, but was not executed here. **The reported AUROC/AUPRC
   therefore reflect the weak fallback features, not the paper's ESM pipeline.**
   That the `simple` backend already reaches ~0.98 AUROC on `human/random` is
   itself evidence that the random split is an easy, shortcut-prone protocol —
   consistent with M1's leakage findings and the paper's own motivation.
2. **No seed sweep / CI.** Single seed; no mean ± std over seeds. The paper
   reports averaged runs.
3. **Split provenance.** We used the reference repo's provided splits verbatim.
   We have **not** re-audited them with the M1 leakage auditor; the `human/random`
   split in particular is expected to carry the kinds of leakage M1 flags, so its
   high numbers should not be read as generalization.
4. **Hyperparameters.** `epochs`, `lr`, `weight_decay`, `batch_size` were set to
   reasonable values (recovered where the reference pinned them, chosen otherwise
   and recorded in the manifest), not tuned to match a target metric.

**Bottom line:** the baseline is understood and faithfully re-implemented at the
level of architecture and training dynamics; the headline metric reproduction is
**pending an ESM run on leakage-audited splits**, which is M3's starting point.
No number here should be cited as a validated ESP-DTI result.

## CPU/GPU parity

The entire pipeline runs on CPU (default) through `resolve_device`; GPU changes
only speed and the feasible ESM-2 model size, never whether any feature exists.
The `esm` backend runs on the resolved device identically.

## Tests

`tests/test_dti_blip.py` — 11 tests: feature shape/determinism/invalid-input,
model forward shapes + L2-norm + odd-dim guard, CLIP-loss degenerate/positive
cases, curriculum pruning conservation, metric edge cases (perfect + single
class), train-only standardization, and a `@slow` CPU smoke training run. Full
suite: **57 passed**.

## Handoff to M3

- Run the `esm` backend end-to-end; report ESM vs. `simple` deltas.
- Re-audit the reference splits with the M1 auditor; re-run on M1's
  certified-clean cold/cluster protocols.
- Seed sweep with mean ± std.
- Revisit D1/D2 (residue-level features, cross-attention, ITM matching) and the
  per-molecule descriptor normalization (D-questionable) as explicit ablations.
