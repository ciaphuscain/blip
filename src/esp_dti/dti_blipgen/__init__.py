"""ESP-DTI-BLIP-Gen: multimodal protein-conditioned generation conditioning (BG1-BG4).

A BLIP-style stack that builds *real* token streams (ESM-2 protein residues, pocket
structure atoms, molecule-graph atoms), fuses them token-wise, and exposes
Protein-Molecule Contrastive (PMC) and Protein-Molecule Matching (PMM) heads to
condition the graph generator.

Separate from ``esp_dti.dti_blip`` (the M2/M3 *prediction* baseline), which stays as
the comparison point. This package is CPU-first and unit-tested for the correctness
properties the BG0 audit specified (permutation-equivariance, E(3)-invariance,
non-inertness, masking, leakage-safe negatives). Its *value* for generation — whether
multimodal conditioning improves samples — needs GPU convergence runs on larger data
and is NOT claimed here; see docs/experiments/blipgen-report.md.
"""
