# M3 — ESP-DTI-BLIP: Component Experiments & Evidence

Status: complete (CPU). M3 tests, under **leakage-controlled cold evaluation**,
whether each component the paper/baseline adds actually improves generalization:
the ESM-2 encoder, the ITC contrastive alignment, the Progressive Sample
Selection (PSS) curriculum, BLIP cross-attention fusion, and BLIP hard-negative
ITM matching. It also measures calibration and uncertainty, which the governing
principles require (outputs are hypotheses, not drugs).

The headline result is partly **negative and is reported as-is**: on a
certified-clean cold split, the added components do **not** improve
discrimination over a plain ESM+fingerprint MLP. Negative evidence is still
evidence; nothing here is tuned or selected to look favourable.

## What M3 delivers (code)

- `esp_dti.protein.esm_embed` — ESM-2 backend now runs end-to-end (sets
  `HF_HUB_DISABLE_XET=1` to avoid the blocked Xet host; on-disk embedding cache).
- `esp_dti.dti_blip.blip` — `ESPDTIBlipModel`: M2 baseline + optional
  `CrossAttentionInteraction` (learned slot tokens, symmetric cross-attention,
  additive fused head) + BLIP hard-negative mining.
- `esp_dti.dti_blip.calibration` — ECE/MCE/Brier + reliability bins + MC-dropout
  predictive mean/std.
- `esp_dti.dti_blip.experiment` — ablation harness: build model from toggles,
  train (with optional ITM loss), evaluate, calibrate, seed-sweep with mean±std.
- `scripts/audit_reference_splits.py` — M3-F leakage re-audit of reference splits.
- `scripts/run_m3_ablation.py` — builds a clean split, audits it, extracts ESM
  features once, runs the additive component ladder.

## M3-F — the reference splits leak (motivates everything else)

Re-auditing the reference `human` splits with the M1 auditor
(`docs/experiments/m3-runs/leakage/`):

| Reference split | protein_exact | compound (connectivity / near-dup) | duplicate pairs | verdict |
|---|---|---|---|---|
| `random` | overlap (expected) | overlap (expected) | **90 CRITICAL** | leaky |
| `cold` (joint) | 0 (clean) | **33 + 40 CRITICAL** | 0 | leaky on drugs |

The reference `cold` split partitions drugs/targets by **raw SMILES/sequence
string identity**. Proteins come out disjoint, but 33 connectivity-identical and
40 near-duplicate (Tanimoto ≥ 0.9) compounds leak across the train/test boundary
— the same molecules written as different SMILES strings. So the M2 "cold"
numbers (AUROC 0.85–0.88) are optimistic for true unseen-drug generalization.
`random` carries 90 identical (drug,protein) pairs across the boundary, inflating
its AUROC 0.977. **Conclusion: component comparisons must not be run on these
splits.** M3-D therefore uses an M1 **drug-cluster-cold** split, certified clean
by the auditor (0 CRITICAL findings).

## M3-A — encoder: ESM-2 vs. the offline `simple` backend

Full `human/cold` (reference split; single seed), identical model/training:

| Protein backend | AUROC | AUPRC | MCC |
|---|---|---|---|
| `simple` (AA-comp + noise) | 0.848 | 0.754 | 0.546 |
| **ESM-2 (8M)** | **0.880** | **0.851** | **0.572** |

Even the smallest ESM-2 (8M params, 320-d, CPU-feasible) improves cold-target
generalization (+0.03 AUROC, +0.10 AUPRC). **Evidence FOR the ESM encoder** —
the single most effective component, and the paper's central claim. (The paper
uses a larger ESM-2; 8M is the CPU-feasible floor and still helps.)

## M3-D — component ablation (the main experiment)

Split: **human drug-cluster-cold** (M1, auditor-passed, 0 CRITICAL).
Backend: ESM-2 (8M). n_train = 4143, n_test = 1305, test positive rate 0.49.
Additive ladder, 3 seeds, 10 epochs; mean ± std.

| Config | AUROC | AUPRC | MCC | ECE ↓ | Brier ↓ |
|---|---|---|---|---|---|
| **C1** plain MLP | **0.884 ± 0.009** | **0.880 ± 0.008** | **0.586 ± 0.022** | 0.161 | 0.179 |
| C2 + PSS curriculum | 0.882 ± 0.004 | 0.880 ± 0.003 | 0.573 ± 0.017 | 0.159 | 0.181 |
| C3 + ITC (CLIP) | 0.882 ± 0.004 | 0.880 ± 0.003 | 0.573 ± 0.017 | 0.159 | 0.181 |
| C4 + cross-attention | 0.873 ± 0.007 | 0.865 ± 0.005 | 0.553 ± 0.051 | 0.174 | 0.195 |
| C5 + ITM hard-neg | 0.880 ± 0.005 | 0.867 ± 0.016 | 0.512 ± 0.019 | **0.128** | 0.205 |

### Evidence for/against each component (the M3 exit criterion)

1. **ESM encoder — FOR.** See M3-A. The one component with clear positive
   evidence.
2. **ITC / CLIP contrastive loss — INERT (evidence against, architectural).**
   C3 equals C2 to three decimals (same AUROC/AUPRC/MCC/ECE/Brier). This is not
   noise: in the baseline architecture the classifier reads the **raw** feature
   halves, while the ITC loss trains only the two projection heads and
   `logit_scale` — parameters that **never feed the classifier**. So ITC cannot
   affect interaction prediction by construction; it only shapes an embedding
   space nothing downstream consumes. A real contrastive benefit would require
   routing the aligned embeddings into the classifier (an M4+ change).
3. **PSS curriculum — no benefit here (slightly against).** C2 vs C1: AUROC
   0.884→0.882, MCC 0.586→0.573 — within noise, not an improvement, on this
   clean cold split at this scale/epoch budget.
4. **Cross-attention fusion — against (as implemented).** C4 vs C3: AUROC
   0.882→0.873, MCC 0.573→0.553, worse ECE and Brier. The learned-slot
   cross-attention over **pooled** vectors adds parameters and hurts
   generalization. A likely cause: there is no genuine token-level structure to
   attend over (ESM is mean-pooled; the drug is a fingerprint) — see Limitations.
5. **ITM hard-negative matching — calibration only.** C5 vs C4: AUROC recovers
   (0.873→0.880) and **ECE is the best of all configs (0.128)**, but MCC is the
   worst (0.512). ITM makes probabilities better-calibrated without improving
   the decision boundary.

**Overall:** the **simplest model (C1, plain ESM+fingerprint MLP) gives the best
discrimination.** Under honest, leakage-controlled cold evaluation the stacked
components do not pay for their complexity on this dataset. This aligns with the
governing principle "scientific correctness before architectural complexity."

## M3-E — calibration & uncertainty

- **Calibration.** All configs are over-confident under distribution shift (ECE
  0.13–0.17 on the cold split). ITM gives the best ECE (0.128); cross-attention
  the worst (0.174). Reliability bins are stored per run in the ablation JSON.
- **MC-dropout uncertainty (20 stochastic passes).** For every config the
  predictive std is markedly **higher on wrong predictions than correct** ones
  (e.g. C1: 0.098 vs 0.037; ~2.6×). So the dropout-based uncertainty is
  *informative* — high variance flags likely-wrong predictions, exactly what a
  downstream ranker (M7) needs to abstain. Cross-attn/ITM models are globally
  more confident (lower std) but preserve the wrong > correct ordering.

## Limitations (why the negative results may not be the last word)

1. **ESM-8M only.** CPU-feasible floor; the paper's larger ESM-2 variants carry
   more signal and might change component interactions. GPU would allow this
   with no code change.
2. **Pooled-feature cross-attention.** Our cross-attention attends over learned
   *slots* derived from pooled vectors, not true residue/atom tokens — because
   the baseline throws token structure away (mean-pool + fingerprint). This is
   the most likely reason cross-attention fails; genuine token-level fusion
   (ESM residues + atom-graph) is the real test, deferred to M4+.
3. **ITM false-negative assumption.** Mismatched in-batch pairs are labelled
   non-interacting; some may be true binders (false negatives).
4. **Single dataset (human), 10 epochs, 3 seeds.** Enough for mean±std and clear
   architectural conclusions (e.g. ITC inertness is exact), not for a tuned
   benchmark claim.
5. **Curriculum budget.** PSS updates every 2 epochs over 10 epochs — a longer
   schedule might behave differently.

## Reproduction

```bash
# leakage re-audit of the reference splits
python scripts/audit_reference_splits.py --data-root <ref>/human/cold   --name human-cold   --split-type cold:drug_id+target_id
python scripts/audit_reference_splits.py --data-root <ref>/human/random --name human-random --split-type random

# encoder comparison (ESM vs simple) on reference cold
python scripts/run_m2.py --data-root <ref>/human/cold --protein-backend esm    --out-dir docs/experiments/m3-runs/esm-human-cold
python scripts/run_m2.py --data-root <ref>/human/cold --protein-backend simple --out-dir docs/experiments/m3-runs/simple-human-cold

# component ablation on the clean drug-cluster-cold split
python scripts/run_m3_ablation.py --data-root <ref>/human/random --protein-backend esm \
    --epochs 10 --seeds 0 1 2 --mc-passes 10 \
    --out docs/experiments/m3-runs/ablation-esm-cluster-cold.json
```

Artifacts: `docs/experiments/m3-runs/` (ablation JSON with per-seed metrics,
calibration bins, MC-dropout; leakage reports; ESM run manifest).

## Tests

`tests/test_blip_m3.py` — 10 tests: cross-attention shapes + forward/halves
consistency + param-count delta, hard-negative mining (mismatched + degenerate),
ECE (calibrated vs over-confident), MC-dropout shapes, harness config guards,
and a `@slow` full BLIP+ITM+calibration pipeline run. Full suite: **67 passed**.

## Handoff to M4+

- Route aligned ITC embeddings into the classifier so contrastive learning is
  not inert; re-test ITC.
- Token-level cross-attention over ESM residues + atom-graph features (the
  honest test of BLIP fusion); re-test C4/C5.
- Larger ESM-2 on GPU; cross-domain (BindingDB/BioSNAP) generalization.
- Carry MC-dropout uncertainty into the M7 evaluator as an abstention signal.
