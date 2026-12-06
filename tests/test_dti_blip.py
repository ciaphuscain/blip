"""M2 ESP-DTI baseline tests: featurization, model, curriculum, and a CPU
smoke training run with the simple (offline) protein backend."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from esp_dti.dti_blip import featurize
from esp_dti.dti_blip.curriculum import ProgressiveSampleManager
from esp_dti.dti_blip.data import FeatureDataset, SplitArrays, build_datasets
from esp_dti.dti_blip.model import ESPDTIModel
from esp_dti.dti_blip.train import TrainConfig, compute_metrics, train

ASPIRIN = "CC(=O)OC1=CC=CC=C1C(=O)O"
CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
SEQ_A = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
SEQ_B = "MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGSEF"


def test_drug_features_shape_and_determinism():
    a = featurize.drug_features(ASPIRIN, 512)
    b = featurize.drug_features(ASPIRIN, 512)
    assert a.shape == (512,)
    assert np.allclose(a, b)  # deterministic
    assert not np.allclose(a, featurize.drug_features(CAFFEINE, 512))


def test_drug_features_invalid_smiles_is_zeros():
    out = featurize.drug_features("not_a_molecule", 512)
    assert out.shape == (512,) and np.all(out == 0)


def test_simple_protein_features_stable_seed():
    a = featurize.simple_protein_features(SEQ_A, 512)
    b = featurize.simple_protein_features(SEQ_A, 512)
    assert a.shape == (512,)
    assert np.allclose(a, b)  # stable across calls (sha1 seed, not hash())
    assert not np.allclose(a, featurize.simple_protein_features(SEQ_B, 512))


def test_model_forward_shapes():
    model = ESPDTIModel(input_dim=64, hidden_dims=(32, 16), projection_dim=8)
    x = torch.randn(5, 64)
    out = model(x)
    assert out["logits"].shape == (5, 2)
    assert out["similarity"].shape == (5, 5)
    assert out["drug_embed"].shape == (5, 8)
    # embeddings are L2-normalized
    assert torch.allclose(out["drug_embed"].norm(dim=1), torch.ones(5), atol=1e-5)


def test_model_rejects_odd_input_dim():
    with pytest.raises(ValueError):
        ESPDTIModel(input_dim=63)


def test_clip_loss_degenerate_batch():
    model = ESPDTIModel(input_dim=64)
    sim = torch.randn(1, 1)
    assert float(model.compute_clip_loss(sim)) == 0.0  # batch < 2 -> 0


def test_clip_loss_positive():
    model = ESPDTIModel(input_dim=64)
    sim = torch.randn(8, 8)
    assert float(model.compute_clip_loss(sim)) > 0.0


def _toy_dataset(n=40, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    # linearly separable-ish: label depends on mean of first half
    X = rng.normal(0, 1, (n, dim)).astype(np.float32)
    y = (X[:, :dim // 2].mean(axis=1) > 0).astype(np.int64)
    return FeatureDataset(X, y)


def test_curriculum_prunes_easy_samples():
    ds = _toy_dataset()
    model = ESPDTIModel(input_dim=32, hidden_dims=(16,), projection_dim=4)
    pss = ProgressiveSampleManager(ds, initial_threshold=0.5, seed=1)
    before = len(pss.get_training_indices())
    pss.update_samples(model, "cpu")
    after = len(pss.get_training_indices())
    assert after <= before
    assert len(pss.remaining_indices) + len(pss.easy_positive_indices) + \
        len(pss.easy_negative_indices) == before


def test_compute_metrics_perfect_and_singleclass():
    m = compute_metrics(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]))
    assert m["auroc"] == 1.0 and m["f1"] == 1.0
    # single-class labels -> auroc NaN, no crash
    m2 = compute_metrics(np.array([1, 1, 1]), np.array([0.9, 0.8, 0.7]))
    assert np.isnan(m2["auroc"])


def test_build_datasets_simple_backend_train_fit():
    train = SplitArrays([ASPIRIN, CAFFEINE, ASPIRIN], [SEQ_A, SEQ_B, SEQ_A],
                        np.array([1, 0, 1]))
    val = SplitArrays([CAFFEINE], [SEQ_B], np.array([0]))
    ds, stats = build_datasets(train, val, None, feature_dim=64, protein_backend="simple")
    assert ds["train"].features.shape == (3, 64)
    assert ds["val"].features.shape == (1, 64)
    assert stats["feature_dim"] == 64
    # train standardized to ~zero mean per column
    assert abs(float(ds["train"].features.mean())) < 1.0


@pytest.mark.slow
def test_cpu_smoke_training_runs():
    train_ds = _toy_dataset(n=80, seed=2)
    val_ds = _toy_dataset(n=20, seed=3)
    cfg = TrainConfig(epochs=3, batch_size=16, use_curriculum=True,
                      curriculum_update_every=1, device="cpu", seed=7)
    _model, history = train({"train": train_ds, "val": val_ds}, input_dim=32,
                           cfg=cfg, verbose=False)
    assert len(history["epochs"]) == 3
    assert "val" in history and len(history["val"]) == 3
    # loss should be finite
    assert np.isfinite(history["epochs"][-1]["loss_total"])
