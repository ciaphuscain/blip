"""ESP-DTI: integrated DTI prediction, target-conditioned 3D generation, and
independent computational evaluation.

Subpackages
-----------
common       Shared infrastructure: device management, config, seeding, manifests.
molecular    Molecular standardization, featurization, graph construction (RDKit).
protein      Protein sequence/structure processing, ESM-2 embedding extraction.
datasets     Dataset ingestion, manifests, splits, and the leakage auditor.
dti_blip     ESP-DTI-BLIP: discriminative DTI model (reproduction + extensions).
dti_gen      ESP-DTI-Gen: target-conditioned 3D molecular generation.
evaluation   ESP-DTI-Eval: independent chemical/docking/ADMET/MD evaluation + ranking.
integration  Formal subsystem interfaces and the end-to-end pipeline.

Design invariants (see docs/):
  * One codebase runs on CPU and GPU. Core imports NEVER require torch/CUDA.
  * No bare ``.cuda()`` calls; all device placement goes through ``common.device``.
  * Data integrity (leakage control, honest negatives) gates every result.
"""

__version__ = "0.0.1"
