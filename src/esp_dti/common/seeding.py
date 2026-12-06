"""Reproducible seeding across random / numpy / torch (torch optional)."""

from __future__ import annotations

import os
import random

from esp_dti.common.device import torch_available


def seed_everything(seed: int = 42, deterministic: bool = True) -> int:
    """Seed Python, NumPy and (if present) torch. Returns the seed used.

    ``deterministic=True`` asks torch for deterministic algorithms where
    possible. We do NOT require bit-identical CPU/GPU results (per spec);
    this only reduces run-to-run variance for reproducibility.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass

    if torch_available():
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            try:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            except Exception:
                pass
    return seed
