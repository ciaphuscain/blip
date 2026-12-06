# ADR-0005: ESP-DTI-BLIP reproduces Wu et al. (AAAI-26) as its M2 baseline

- Status: Accepted
- Date: 2026-12-06

## Context
"Original ESP-DTI" was ambiguous until the user provided the paper: Wu, Lv,
Zhang, Cui, "Generalizable DTI Prediction via ESM-2 Representations and
Progressive Contrastive Curriculum Learning," AAAI-26
(code: github.com/qianwindfeng/ESP-DTI).

## Decision
M2 reproduces that method: ESM-2 (frozen, mean-pool + self-attn block) + RDKit
drug features (Morgan∥MACCS∥descriptors) + CLIP-style symmetric InfoNCE +
Progressive Sample Selection curriculum + MLP classifier;
`L_total = L_cls + lambda_clip*L_clip + lambda_contrast*L_contrast`.
BLIP cross-attention + ITM matching (M3) are extensions evaluated by ablation.

## Known reproduction gaps (do not invent values)
- lambda_clip, lambda_contrast, curriculum step Delta, projection dim not stated.
- "Same partitions/preprocessing as MlanDTI datasets" — must obtain that spec.

## Scientific caveat
In-domain AUC/AUPR ~0.99 reflects known redundancy/easy-negative inflation in
Human/C.elegans/BindingDB. Center the cold-start and cross-domain protocols.

## Consequences
M2 is well-defined; gaps are swept, not guessed. Reference repo attached via
add_repo when M2 begins.
