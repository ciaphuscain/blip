"""M3 tests: BLIP cross-attention + ITM, calibration/uncertainty, and the
ablation harness config/plumbing. CPU-only; no network (simple backend)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from esp_dti.dti_blip.blip import CrossAttentionInteraction, ESPDTIBlipModel
from esp_dti.dti_blip.calibration import (
    expected_calibration_error,
    mc_dropout_predict,
)
from esp_dti.dti_blip.data import FeatureDataset
from esp_dti.dti_blip.experiment import ExperimentConfig, run_single


def _toy(n=80, dim=64, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(0, 1, (n, dim)).astype(np.float32)
    y = (X[:, : dim // 2].mean(1) + 0.3 * r.normal(0, 1, n) > 0).astype(np.int64)
    return FeatureDataset(X, y)


# ---- cross-attention ----

def test_cross_attention_output_shape():
    ca = CrossAttentionInteraction(feature_dim=32, d_model=16, n_tokens=3, n_heads=2)
    d = torch.randn(5, 32)
    p = torch.randn(5, 32)
    out = ca(d, p)
    assert out.shape == (5, ca.output_dim) == (5, 32)


def test_blip_forward_and_halves_consistent():
    m = ESPDTIBlipModel(input_dim=64, hidden_dims=(32, 16), projection_dim=8,
                        use_cross_attention=True, ca_d_model=16, ca_tokens=3, ca_heads=2)
    m.eval()
    x = torch.randn(4, 64)
    o1 = m(x)
    o2 = m.forward_halves(x[:, :32], x[:, 32:])
    assert o1["logits"].shape == (4, 2)
    assert torch.allclose(o1["logits"], o2["logits"], atol=1e-6)
    assert o1["similarity"].shape == (4, 4)


def test_blip_cross_attention_adds_params():
    no_ca = ESPDTIBlipModel(input_dim=64, use_cross_attention=False)
    with_ca = ESPDTIBlipModel(input_dim=64, use_cross_attention=True)
    n_no = sum(p.numel() for p in no_ca.parameters())
    n_with = sum(p.numel() for p in with_ca.parameters())
    assert n_with > n_no
    assert no_ca.cross_attn is None and with_ca.cross_attn is not None


# ---- ITM hard-negative mining ----

def test_hard_negative_mining_is_mismatched():
    m = ESPDTIBlipModel(input_dim=32, use_cross_attention=True)
    # similarity where the hardest off-diagonal is deterministic
    sim = torch.tensor([[5.0, 2.0, 1.0],
                        [0.0, 5.0, 3.0],
                        [4.0, 0.0, 5.0]])
    drug_idx, prot_idx = m.mine_hard_negatives(sim)
    assert drug_idx.shape == prot_idx.shape == (6,)
    # no mined pair is the diagonal (i,i)
    assert not any(int(d) == int(p) for d, p in zip(drug_idx, prot_idx))
    # drug 0's hardest protein is column 1 (value 2.0, since diag masked)
    assert int(prot_idx[0]) == 1


def test_hard_negative_mining_degenerate():
    m = ESPDTIBlipModel(input_dim=32, use_cross_attention=True)
    d, p = m.mine_hard_negatives(torch.randn(1, 1))
    assert d.shape == p.shape == (1,)


# ---- calibration ----

def test_ece_perfect_calibration_low():
    # confident + correct -> low ECE
    labels = np.array([0, 0, 1, 1])
    probs = np.array([0.02, 0.03, 0.98, 0.97])
    cal = expected_calibration_error(labels, probs, n_bins=10)
    assert cal["ece"] < 0.1 and cal["brier"] < 0.05
    assert abs(sum(b["count"] for b in cal["bins"]) - 4) == 0


def test_ece_overconfident_wrong_high():
    labels = np.array([0, 0, 1, 1])
    probs = np.array([0.99, 0.98, 0.01, 0.02])  # confident + wrong
    cal = expected_calibration_error(labels, probs, n_bins=10)
    assert cal["ece"] > 0.8


def test_mc_dropout_shapes():
    m = ESPDTIBlipModel(input_dim=64, hidden_dims=(32,), dropout_rate=0.5,
                        use_cross_attention=False)
    ds = _toy(dim=64, n=20)
    mean, std, labels = mc_dropout_predict(m, ds, "cpu", passes=5, batch_size=8)
    assert mean.shape == std.shape == labels.shape == (20,)
    assert (std >= 0).all()


# ---- experiment harness ----

def test_config_rejects_invalid_combos():
    with pytest.raises(ValueError):
        ExperimentConfig(model_type="baseline", use_cross_attention=True)
    with pytest.raises(ValueError):
        ExperimentConfig(model_type="blip", use_itm=True, use_cross_attention=False)


@pytest.mark.slow
def test_run_single_blip_full_pipeline():
    ds = {"train": _toy(120, seed=1), "val": _toy(40, seed=2), "test": _toy(40, seed=3)}
    cfg = ExperimentConfig(name="t", model_type="blip", use_clip=True,
                           use_cross_attention=True, use_itm=True, use_curriculum=True,
                           epochs=2, batch_size=16, device="cpu")
    res, _ = run_single(ds, 64, cfg, seed=0, calibrate=True, mc_passes=3)
    assert "test" in res and "auroc" in res["test"]
    assert "calibration" in res and "ece" in res["calibration"]
    assert "mc_dropout" in res
