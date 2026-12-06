"""Centralized device management (Part III of the project spec).

Rules enforced here:
  * One codebase, CPU + GPU. Importing this module NEVER requires torch.
  * Torch is imported lazily, only when actually needed.
  * No module anywhere else should call ``torch.cuda`` directly or hardcode a
    device; they call :func:`resolve_device` / :func:`get_torch_device`.
  * A GPU requested but unavailable raises a CLEAR error instead of silently
    falling back, so experiments never run on the wrong device unnoticed.

Supported requests: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:<idx>"``, ``"mps"``.
"""

from __future__ import annotations

import importlib.util
import platform
from typing import Any

VALID_PREFIXES = ("cpu", "cuda", "mps")


def torch_available() -> bool:
    """True iff PyTorch is importable (without importing it)."""
    return importlib.util.find_spec("torch") is not None


def _torch() -> Any:
    import torch  # local import keeps module torch-free until needed

    return torch


def cuda_available() -> bool:
    """True iff torch is installed AND a CUDA GPU is visible."""
    if not torch_available():
        return False
    try:
        return bool(_torch().cuda.is_available())
    except Exception:
        return False


def mps_available() -> bool:
    """True iff torch is installed AND Apple MPS is available."""
    if not torch_available():
        return False
    try:
        backends = getattr(_torch(), "backends", None)
        mps = getattr(backends, "mps", None)
        return bool(mps is not None and mps.is_available())
    except Exception:
        return False


def resolve_device(request: str = "auto") -> str:
    """Resolve a device request to a concrete device string.

    Pure-string logic so it is fully testable without torch. Raises on an
    impossible request (e.g. CUDA with no GPU) rather than falling back.
    """
    req = (request or "auto").strip().lower()

    if req == "auto":
        if cuda_available():
            return "cuda"
        if mps_available():
            return "mps"
        return "cpu"

    if req == "cpu":
        return "cpu"

    if req == "cuda" or req.startswith("cuda:"):
        if not torch_available():
            raise RuntimeError(
                f"Device {request!r} requested but PyTorch is not installed. "
                "Install the 'gpu' (or 'ml-cpu') extra, or use device='cpu'/'auto'."
            )
        if not cuda_available():
            raise RuntimeError(
                f"Device {request!r} requested but no CUDA GPU is available. "
                "This environment has no GPU; use device='cpu' or device='auto'."
            )
        if req.startswith("cuda:"):
            idx = req.split(":", 1)[1]
            if not idx.isdigit():
                raise ValueError(f"Malformed CUDA device request: {request!r}")
            n = _torch().cuda.device_count()
            if int(idx) >= n:
                raise RuntimeError(
                    f"CUDA device index {idx} requested but only {n} GPU(s) visible."
                )
        return req

    if req == "mps":
        if not mps_available():
            raise RuntimeError(
                f"Device {request!r} requested but Apple MPS is not available."
            )
        return "mps"

    raise ValueError(
        f"Unrecognized device request {request!r}. "
        f"Expected one of: auto, cpu, cuda, cuda:<idx>, mps."
    )


def get_torch_device(request: str = "auto") -> Any:
    """Return a ``torch.device`` for the resolved request. Requires torch."""
    if not torch_available():
        raise RuntimeError(
            "get_torch_device requires PyTorch. Install the 'ml-cpu' or 'gpu' extra."
        )
    return _torch().device(resolve_device(request))


def describe_compute() -> dict:
    """Human- and log-readable snapshot of the compute environment.

    Safe to call without torch. Used by run manifests so every experiment
    records exactly where it ran.
    """
    info: dict = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch_available": torch_available(),
        "cuda_available": cuda_available(),
        "mps_available": mps_available(),
        "resolved_auto_device": resolve_device("auto"),
    }
    try:
        import os

        info["cpu_count"] = os.cpu_count()
    except Exception:
        info["cpu_count"] = None

    if torch_available():
        t = _torch()
        info["torch_version"] = getattr(t, "__version__", None)
        if cuda_available():
            try:
                info["cuda_device_count"] = t.cuda.device_count()
                info["cuda_device_names"] = [
                    t.cuda.get_device_name(i) for i in range(t.cuda.device_count())
                ]
                info["cuda_version"] = getattr(t.version, "cuda", None)
            except Exception:
                pass
    return info
