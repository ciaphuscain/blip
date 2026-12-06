"""ESP-DTI baseline trainer (M2), faithful to the reference training loop.

Loss (recovered from the reference, code is ground truth):
    total = cls_CE(logits, y) + clip_weight * clip_InfoNCE(similarity)
and, once the curriculum pool has shrunk to <= min_remaining_ratio of the data,
an additional easy-sample term is added each step:
    total += easy_weight * cls_CE(easy_logits, easy_y)
with clip_weight = easy_weight = 0.5 (reference defaults).

The PSS curriculum (ProgressiveSampleManager) re-scores and prunes the training
pool every ``curriculum_update_every`` epochs.

Everything runs on the resolved device; CPU is the default and fully supported.
Metrics are the standard DTI binary set: AUROC, AUPRC, F1, MCC, accuracy.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from esp_dti.common.device import resolve_device
from esp_dti.common.seeding import seed_everything
from esp_dti.dti_blip.curriculum import ProgressiveSampleManager
from esp_dti.dti_blip.model import ESPDTIModel


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-5
    clip_weight: float = 0.5
    easy_weight: float = 0.5
    dropout_rate: float = 0.2
    projection_dim: int = 128
    hidden_dims: tuple = (512, 256, 128)
    clip_temperature: float = 0.07
    use_curriculum: bool = True
    curriculum_update_every: int = 2
    min_remaining_ratio: float = 0.5
    device: str = "auto"
    seed: int = 42


def compute_metrics(labels: np.ndarray, probs: np.ndarray) -> dict:
    """AUROC/AUPRC/F1/MCC/accuracy at threshold 0.5. Robust to single-class sets."""
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        matthews_corrcoef,
        roc_auc_score,
    )

    preds = (probs >= 0.5).astype(int)
    out = {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, preds)) if len(set(labels)) > 1 else 0.0,
    }
    if len(set(labels)) > 1:
        out["auroc"] = float(roc_auc_score(labels, probs))
        out["auprc"] = float(average_precision_score(labels, probs))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


@torch.no_grad()
def evaluate(model, dataset, device, batch_size: int = 128) -> dict:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probs_all, labels_all = [], []
    for X, y in loader:
        out = model(X.to(device))
        p = torch.softmax(out["logits"], dim=1)[:, 1]
        probs_all.append(p.cpu().numpy())
        labels_all.append(y.numpy())
    probs = np.concatenate(probs_all)
    labels = np.concatenate(labels_all)
    return compute_metrics(labels, probs)


def train(
    datasets: dict,
    input_dim: int,
    cfg: TrainConfig | None = None,
    *,
    out_dir: str | Path | None = None,
    verbose: bool = True,
):
    """Train the baseline. Returns (model, history dict). Writes a run manifest
    + metrics to out_dir if given."""
    cfg = cfg or TrainConfig()
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)

    train_ds = datasets["train"]
    model = ESPDTIModel(
        input_dim=input_dim,
        hidden_dims=tuple(cfg.hidden_dims),
        dropout_rate=cfg.dropout_rate,
        projection_dim=cfg.projection_dim,
        clip_temperature=cfg.clip_temperature,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    pss = ProgressiveSampleManager(
        train_ds, min_remaining_ratio=cfg.min_remaining_ratio, seed=cfg.seed
    ) if cfg.use_curriculum else None

    history = {"epochs": [], "val": [], "curriculum": []}
    t0 = time.time()

    for epoch in range(cfg.epochs):
        model.train()
        if pss is not None and epoch > 0 and epoch % cfg.curriculum_update_every == 0:
            pss.update_samples(model, device)

        indices = pss.get_training_indices() if pss is not None else list(range(len(train_ds)))
        remaining_ratio = len(indices) / len(train_ds)
        loader = DataLoader(
            Subset(train_ds, indices), batch_size=cfg.batch_size, shuffle=True, drop_last=False
        )

        ep_total = ep_cls = ep_clip = ep_easy = 0.0
        n_batches = 0
        use_easy = pss is not None and remaining_ratio <= cfg.min_remaining_ratio

        for X, y in loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            cls_loss = F.cross_entropy(out["logits"], y)
            clip_loss = model.compute_clip_loss(out["similarity"])
            loss = cls_loss + cfg.clip_weight * clip_loss

            easy_val = 0.0
            if use_easy:
                X_easy, y_easy, _, _ = pss.get_contrastive_batch(cfg.batch_size)
                if X_easy is not None:
                    eo = model(X_easy.to(device))
                    easy_loss = F.cross_entropy(eo["logits"], y_easy.to(device))
                    loss = loss + cfg.easy_weight * easy_loss
                    easy_val = float(easy_loss.item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ep_total += float(loss.item())
            ep_cls += float(cls_loss.item())
            ep_clip += float(clip_loss.item()) if torch.is_tensor(clip_loss) else float(clip_loss)
            ep_easy += easy_val
            n_batches += 1

        n_batches = max(n_batches, 1)
        epoch_rec = {
            "epoch": epoch,
            "remaining_ratio": round(remaining_ratio, 4),
            "used_easy_term": use_easy,
            "loss_total": round(ep_total / n_batches, 4),
            "loss_cls": round(ep_cls / n_batches, 4),
            "loss_clip": round(ep_clip / n_batches, 4),
            "loss_easy": round(ep_easy / n_batches, 4),
        }
        history["epochs"].append(epoch_rec)
        if pss is not None:
            history["curriculum"].append(
                {"epoch": epoch, "remaining": len(indices),
                 "threshold": round(pss.current_threshold, 3)}
            )

        if "val" in datasets:
            val_metrics = evaluate(model, datasets["val"], device)
            val_metrics["epoch"] = epoch
            history["val"].append(val_metrics)
            if verbose:
                print(f"epoch {epoch:3d} | loss {epoch_rec['loss_total']:.4f} "
                      f"| remain {remaining_ratio:.2f} | val AUROC "
                      f"{val_metrics.get('auroc', float('nan')):.4f}")
        elif verbose:
            print(f"epoch {epoch:3d} | loss {epoch_rec['loss_total']:.4f} "
                  f"| remain {remaining_ratio:.2f}")

    history["train_seconds"] = round(time.time() - t0, 2)
    if "test" in datasets:
        history["test"] = evaluate(model, datasets["test"], device)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        manifest = {
            "config": asdict(cfg),
            "input_dim": input_dim,
            "device": str(device),
            "n_train": len(train_ds),
            "history": history,
        }
        (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return model, history
