"""CPU-first device management tests (run with or without torch installed)."""

import pytest

from esp_dti.common import device


def test_cpu_always_resolves():
    assert device.resolve_device("cpu") == "cpu"


def test_auto_resolves_to_concrete():
    assert device.resolve_device("auto") in ("cpu", "cuda", "mps")


def test_auto_is_cpu_when_no_accelerator():
    if not device.cuda_available() and not device.mps_available():
        assert device.resolve_device("auto") == "cpu"


def test_cuda_without_gpu_raises_clearly():
    if not device.cuda_available():
        with pytest.raises(RuntimeError) as exc:
            device.resolve_device("cuda")
        # error must be actionable, not a silent fallback
        assert "cpu" in str(exc.value).lower()


def test_bad_request_raises_valueerror():
    with pytest.raises(ValueError):
        device.resolve_device("gpu0")


def test_describe_compute_is_safe_without_torch():
    info = device.describe_compute()
    assert "resolved_auto_device" in info
    assert info["torch_available"] in (True, False)
