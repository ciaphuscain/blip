# GPU setup

Everything in this project runs on CPU. A GPU changes speed and the feasible scale, never
whether a feature exists. This guide gets a GPU machine ready for the convergence runs
that the evidence gates are waiting on.

## 1. Check the hardware and driver

```bash
nvidia-smi
```

This must print your GPU and a driver version. If it does not, install the NVIDIA driver
first; nothing below will work without it. The `CUDA Version` shown in the top-right is the
highest CUDA runtime that driver supports.

## 2. Create the environment

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[ml-cpu,dev]"
```

This installs the project and its ML dependencies (RDKit, transformers, scipy, and the rest)
with a CPU torch. Replace that torch in the next step.

## 3. Install the CUDA build of torch

Get the exact command for your system from https://pytorch.org/get-started/locally/ (choose
Linux, pip, and the CUDA version your driver supports). It looks like this, with `cuXXX`
replaced by the version from that page:

```bash
python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cuXXX
```

Pick a CUDA build no newer than the one your driver reports in step 1. A newer build fails
at runtime even though the install succeeds.

## 4. Verify the GPU is usable

```bash
python -I scripts/show_env.py          # reports cuda_available and the device names
python -I scripts/gpu_preflight.py     # real forward + backward pass on the GPU
python -I -m pytest tests/test_gpu.py -v
```

`gpu_preflight.py` exits non-zero if the GPU is not usable, so you can put it at the top of a
batch script and stop before a long run on a broken setup. `tests/test_gpu.py` is skipped on
CPU-only machines and runs the GraphGenerator, the multimodal conditioner, and the checkpoint
round-trip on CUDA.

## 5. Run the scale-up experiments

Every driver takes `--device`. Use `auto` to pick the GPU when one is visible, or `cuda` to
require it (the run then fails loudly rather than silently falling back to CPU):

```bash
python -I scripts/run_bg_gate.py --device cuda --cache data/big/cache.pkl \
    --epochs 2000 --d-model 256 --samples 20 \
    --out docs/experiments/bg-gate-runs/run-gpu.json --ckpt data/bg-gate/graphgen-gpu.pt
```

The full scale-up path (larger data, longer schedules, training the multimodal conditioner)
is in [`bg-gate-handoff.md`](bg-gate-handoff.md).

## Notes

- **Determinism.** GPU kernels are not bit-identical to CPU, and some CUDA ops are
  non-deterministic across runs. Compare GPU results with each other or with a tolerance, not
  with CPU results to the last digit.
- **Memory.** If a run runs out of GPU memory, lower `--d-model` or the batch size first.
  The pocket and graph models are small; the usual culprit is a long molecule.
- **Checkpoints move across devices.** A checkpoint saved on GPU loads on CPU with
  `GraphGenerator.load(path, device="cpu")`, so a GPU run can be evaluated on a laptop.
- **Apple Silicon.** `--device mps` is supported by the device layer, but it is not part of the
  test suite and has not been verified here. Treat it as untested.
- **This sandbox has no GPU.** Its torch build includes CUDA, but no device is visible, so the
  GPU tests skip and the preflight reports the failure. The GPU path has been written and
  reviewed, not run on hardware.
