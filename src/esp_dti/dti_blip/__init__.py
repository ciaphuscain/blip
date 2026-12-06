"""ESP-DTI-BLIP: discriminative DTI prediction.

Scope:
  * M2 reproduction of the ESP-DTI baseline (ESM-2 + fingerprint drug encoder +
    CLIP-style symmetric contrastive alignment + Progressive Sample Selection
    curriculum + MLP classifier; L_total = L_cls + lambda_clip*L_clip +
    lambda_contrast*L_contrast).
  * M3 BLIP-style extensions (pair-specific cross-attention + ITM matching head)
    evaluated by ablation under cold/cross-domain splits.
"""
