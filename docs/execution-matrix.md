# CPU / GPU Execution Matrix (M0)

Principle: **one codebase; GPU changes scale and speed, never whether a feature
exists.** CPU paths for encoders rely on **caching** ESM-2/ChemBERTa outputs to
disk (computed once).

| Workload | CPU | Single GPU | Multi-GPU |
|---|---|---|---|
| Dataset preprocessing | Supported (primary) | Optional | Usually unnecessary |
| Molecular standardization | Supported | Usually unnecessary | Unnecessary |
| Protein preprocessing | Supported | Optional | Usually unnecessary |
| ESM-2 embedding extraction | Supported (small models, cached) | Accelerated (650M+, big batches) | Optional |
| DTI inference | Supported | Accelerated | Optional |
| DTI training | smoke/tiny/small | Main path | Optional (defer, P3) |
| Pocket processing | Supported | Optional | Usually unnecessary |
| 3D generator inference | Reduced-scale supported | Accelerated | Optional |
| 3D generator training | Smoke only (correctness) | Main path | Optional (defer, P3) |
| Molecular reconstruction | Supported | Usually unnecessary | Unnecessary |
| Docking (Vina) | Supported (CPU tool) | n/a | Parallel by candidate |
| ADMET | Tool-dependent | Tool-dependent | Tool-dependent |
| Molecular dynamics (OpenMM) | Where feasible (short) | Optional acceleration | Tool-dependent |
| Testing | Supported (full CPU suite) | + GPU + consistency tests | Optional |

**Realistic on CPU here:** all data engineering, standardization, leakage audit,
cached embedding extraction with small ESM-2, smoke/tiny BLIP training, inference,
reconstruction, Vina docking, reduced-scale end-to-end demo, the full unit suite.

**Benefits substantially from GPU:** ESM-2 650M embedding at scale, base/large
BLIP training, cross-attention/matching training, hyperparameter sweeps.

**Practically GPU-intensive:** full 3D generative training (diffusion/flow), large
sampling runs.

## Device-management contract

- All device selection goes through `esp_dti.common.device.resolve_device`
  (`auto|cpu|cuda|cuda:<idx>|mps`).
- A GPU request with no GPU raises a clear error (no silent CPU fallback).
- No module calls `torch.cuda` directly or hardcodes a device.
- Every run manifest records the resolved device + hardware (see
  `common.run_manifest`). CPU/GPU numerical results need not be bit-identical.
