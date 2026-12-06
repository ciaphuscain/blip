"""Seeding reproducibility (CPU, no torch required)."""
import random
from esp_dti.common.seeding import seed_everything


def test_seed_returns_value():
    assert seed_everything(123) == 123


def test_python_random_reproducible():
    seed_everything(7)
    a = [random.random() for _ in range(5)]
    seed_everything(7)
    b = [random.random() for _ in range(5)]
    assert a == b


def test_numpy_reproducible():
    import numpy as np
    seed_everything(99)
    a = np.random.rand(4)
    seed_everything(99)
    b = np.random.rand(4)
    assert (a == b).all()
