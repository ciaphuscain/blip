"""Shared infrastructure for ESP-DTI (device, config, seeding, run manifests).

Everything here must import and run on a CPU-only machine with no torch
installed. Torch is imported lazily and only when a tensor operation is
actually requested.
"""

from esp_dti.common.device import (
    cuda_available,
    describe_compute,
    mps_available,
    resolve_device,
    torch_available,
)
from esp_dti.common.seeding import seed_everything

__all__ = [
    "cuda_available",
    "describe_compute",
    "mps_available",
    "resolve_device",
    "torch_available",
    "seed_everything",
]
