"""Preflight check for a GPU machine. Run before any long experiment.

Checks, in order: torch is importable, CUDA is visible, each GPU's name and memory,
and that a real forward + backward pass runs on the GPU. Exits non-zero on any failure
so a batch script can stop before wasting hours on a broken setup.

Usage:
    python -I scripts/gpu_preflight.py [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import sys

from esp_dti.common.device import describe_compute, resolve_device


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", help="device to verify (default cuda)")
    args = ap.parse_args()

    report: dict = {"compute": describe_compute(), "checks": {}}
    ok = True

    try:
        dev = resolve_device(args.device)
        report["checks"]["resolve_device"] = {"ok": True, "resolved": dev}
    except (RuntimeError, ValueError) as e:
        report["checks"]["resolve_device"] = {"ok": False, "error": str(e)}
        print(json.dumps(report, indent=2))
        print("\nPREFLIGHT FAILED: the requested device is not usable here.", file=sys.stderr)
        return 1

    import torch

    if dev.startswith("cuda"):
        props = torch.cuda.get_device_properties(0)
        report["checks"]["gpu"] = {
            "ok": True,
            "name": props.name,
            "memory_gb": round(props.total_memory / 1e9, 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "torch_cuda_build": torch.version.cuda,
        }

    # a real forward + backward pass, not just a device query
    try:
        t = torch.device(dev)
        lin = torch.nn.Linear(64, 64).to(t)
        x = torch.randn(32, 64, device=t)
        loss = lin(x).pow(2).mean()
        loss.backward()
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        ok_fb = bool(torch.isfinite(loss).item())
        report["checks"]["forward_backward"] = {"ok": ok_fb, "device": dev}
        ok = ok and ok_fb
    except Exception as e:  # noqa: BLE001 - report any device failure verbatim
        report["checks"]["forward_backward"] = {"ok": False, "error": str(e)}
        ok = False

    print(json.dumps(report, indent=2))
    if ok:
        print(f"\nPREFLIGHT OK: {dev} is ready.")
        return 0
    print("\nPREFLIGHT FAILED: see the checks above.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
