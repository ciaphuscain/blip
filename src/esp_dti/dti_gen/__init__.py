"""ESP-DTI-Gen: target-conditioned 3D molecular generation.

M5 (built): E(3)-equivariant pocket-conditioned diffusion over ligand
coordinates + atom types.
  * represent  — ligand/pocket tensorization + decode to RDKit.
  * egnn       — E(3)-equivariant graph net (equivariance unit-tested).
  * diffusion  — cosine DDPM + pocket-conditioned EGNN denoiser (stabilized
                 sampling: coord normalization + x0 clamping).
  * generate   — Generator (train/sample/reconstruct) behind one interface, so
                 M6 can swap in flow-matching/autoregressive.
  * eval_gen   — validity, clash, bonded-NN, pocket containment, recon RMSD.

M6 (future): chemical-validity-by-construction, size prior, stronger pocket
conditioning, diffusion-vs-flow-matching, GVP / optional ESM-2 pocket features.
"""
