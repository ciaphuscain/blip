"""Config system tests."""

import pytest

from esp_dti.common import config


def test_default_loads():
    cfg = config.load_config()
    assert cfg["seed"] == 42
    assert "loss" in cfg and "lambda_clip" in cfg["loss"]


def test_size_profile_overrides_default():
    base = config.load_config()
    smoke = config.load_config(size="smoke")
    assert smoke["size"] == "smoke"
    # smoke must shrink the model relative to default
    assert smoke["model"]["proj_dim"] < base["model"]["proj_dim"]
    # deep-merge must preserve untouched default keys
    assert "paths" in smoke


def test_unknown_size_rejected():
    with pytest.raises(ValueError):
        config.load_config(size="enormous")


def test_overrides_win():
    cfg = config.load_config(overrides={"training": {"epochs": 3}})
    assert cfg["training"]["epochs"] == 3
    # sibling keys under training survive the merge
    assert "batch_size" in cfg["training"]


def test_config_hash_is_stable_and_sensitive():
    a = config.load_config()
    b = config.load_config()
    assert config.config_hash(a) == config.config_hash(b)
    c = config.load_config(overrides={"seed": 7})
    assert config.config_hash(c) != config.config_hash(a)


def test_all_size_profiles_load():
    for size in config.VALID_SIZES:
        cfg = config.load_config(size=size)
        assert cfg["size"] == size
