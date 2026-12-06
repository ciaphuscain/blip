# Compute Feasibility (M0)

Measured facts vs. estimates are kept separate. **Measured** = observed in this
session; **Estimate** = to be profiled before any large run is trusted.

## Measured — this cloud session (2026-12-06)

| Resource | Value |
|---|---|
| CPU | 4 vCPU, Intel Xeon @ 2.30 GHz |
| RAM | 15 GiB |
| GPU | **none** (`nvidia-smi` absent) |
| Disk free | ~61 GB |
| Python | 3.13.18 |
| Installed | numpy, pandas, pyyaml, pytest (torch/rdkit/biopython/sklearn absent) |

Implication: this session validates the **CPU-only** path. GPU-scale training is
expected on the user's own hardware (A-08), not here.

## Estimates (profile before trusting)

| Item | Estimate | Note |
|---|---|---|
| ESM-2 650M weights | ~2.5 GB fp32 | GPU for training; CPU only for one-time cached embedding |
| ESM-2 35M/150M | comfortable on CPU | dev/default; `tiny`/`small` profiles |
| Human/C.elegans preprocessing + tiny BLIP train | minutes on CPU | small datasets |
| BindingDB/ChEMBL preprocessing | fits 15 GiB with streaming | embedding cache is the enabler; watch 61 GB budget |
| CrossDocked2020 raw | tens of GB | may exceed this disk → subset for CPU dev; full prep on GPU box |
| 3D-gen full training | GPU-class | CPU = correctness/smoke only |
| Reduced-scale end-to-end demo (predict→generate few→reconstruct→dock) | CPU-feasible | the M8 CPU target |
| Docking (Vina) | CPU tool | parallelize across candidates by core |

## Policy

- Profile pilot runs (hardware, RAM/VRAM, throughput, latency, peak memory)
  **before** committing to large training; record in run manifests.
- Report GPU speedups only when measured under comparable conditions.
- CPU compatibility ≠ CPU/GPU performance parity — it means the same code runs.

## Memory/throughput levers to investigate (M1+)

Frozen encoders + embedding caching (primary CPU enabler), gradient
accumulation, memory-mapped datasets / streaming, mixed precision (GPU only),
activation checkpointing, efficient attention, pocket cropping, CPU thread
tuning. Benchmark each on the target device; do not assume a GPU optimization
helps on CPU.
