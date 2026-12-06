# CPU Setup Guide

ESP-DTI's core installs and runs on a CPU-only machine with **no CUDA**.

## 1. Core only (foundation: config, device mgmt, manifests, tests)

```bash
pip install -e .
python scripts/show_env.py   # should report torch_available: false, resolved_auto_device: cpu
python -m pytest -q          # CPU suite, green without torch/rdkit
```

Core dependencies: numpy, pandas, pyyaml. No CUDA, no large ML wheels.

## 2. CPU ML stack (torch CPU wheel, RDKit, sklearn, Biopython)

Install torch's **CPU** build explicitly so no CUDA runtime is pulled in:

```bash
pip install -e '.[ml-cpu]' --extra-index-url https://download.pytorch.org/whl/cpu
```

Verify torch sees CPU only:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# expect: <version> False
```

RDKit wheels are published on PyPI for recent Python; if your platform lacks a
wheel, use a conda-forge environment for RDKit specifically.

## 3. GPU hardware (user's own machine)

```bash
pip install -e '.[gpu]'   # then install the CUDA torch build matching your drivers
```

Select the device explicitly or let it auto-detect:

```bash
python scripts/show_env.py
# cuda_available: true, resolved_auto_device: cuda
```

All code paths honor `device: auto|cpu|cuda|cuda:<idx>|mps` in configs; a GPU
request on a machine without a GPU fails with a clear error rather than silently
using CPU.

## 4. Proxy / offline notes

This environment routes HTTPS through a proxy. If a `pip install` or a model
download fails TLS/transfer, consult the environment's proxy README rather than
disabling TLS. Large model/dataset downloads should go to `data/raw/` (untracked)
and be referenced via manifests.
