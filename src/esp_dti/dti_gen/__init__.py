"""ESP-DTI-Gen: target-conditioned 3D molecular generation.

M5 (built): E(3)-equivariant pocket-conditioned diffusion over ligand
coordinates + atom types.
  * represent  — ligand/pocket tensorization + decode to RDKit.
  * egnn       — E(3)-equivariant graph net (equivariance unit-tested).
  * diffusion  — cosine DDPM + pocket-conditioned EGNN denoiser (stabilized
                 sampling: coord normalization + x0 clamping).
  * generate   — Generator (train/sample/reconstruct) behind one interface;
                 GenConfig.method ∈ {diffusion, flow} selects the formulation.
  * eval_gen   — validity (both decoders), clash, bonded-NN, containment, RMSD.

M6 (built): conditional flow matching on the same equivariant net
(diffusion-vs-flow head-to-head); empirical ligand-size prior; valence-aware
validity decoder (0%→100% connectivity-valid, bond orders not perceived);
noise-fixed pocket-swap counterfactual showing genuine pocket conditioning;
reflection-invariance (chirality) limitation documented + unit-tested.
  * flow        — rectified-flow / conditional flow matching (velocity field).
  * size_prior  — empirical p(n_ligand | pocket).

M7 (next): ESP-DTI-Eval — independent chemical/ADMET/synthetic-accessibility
evaluation + a validated docking protocol; shares no parameters with the
generator.
"""
