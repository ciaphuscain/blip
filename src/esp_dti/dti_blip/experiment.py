"""M3 ablation harness: build a model from toggles, train (with optional ITM
hard-negative loss), evaluate under a split, measure calibration/uncertainty,
and sweep over seeds with mean +/- std.

Ablation axes (each independently on/off):
  * model_type:  baseline (M2 MLP) | blip (adds cross-attention fusion)
  * use_clip:    the ITC symmetric InfoNCE alignment loss
  * use_cross_attention: cross-attention fusion branch (blip only)
  * use_itm:     BLIP hard-negative matching loss on the fused head (blip only)
  * use_curriculum: Progressive Sample Selection

The per-step loss:
    total = CE(logits, y)
          + clip_weight * ITC            (if use_clip)
          + itm_weight  * CE(hardneg, 0) (if use_itm)
          + easy_weight * CE(easy, y)    (if curriculum pool <= min_remaining)
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from esp_dti.common.device import resolve_device
from esp_dti.common.seeding import seed_everything
from esp_dti.dti_blip.blip import ESPDTIBlipModel
from esp_dti.dti_blip.calibration import expected_calibration_error, mc_dropout_predict
from esp_dti.dti_blip.curriculum import ProgressiveSampleManager
from esp_dti.dti_blip.model import ESPDTIModel
from esp_dti.dti_blip.train import evaluate


@dataclass
class ExperimentConfig:
    name: str = "exp"
    model_type: str = "baseline"          # baseline | blip
    use_clip: bool = True
    use_cross_attention: bool = False
    use_itm: bool = False
    use_curriculum: bool = True
    epochs: int = 12
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-5
    dropout_rate: float = 0.2
    projection_dim: int = 128
    hidden_dims: tuple = (512, 256, 128)
    clip_temperature: float = 0.07
    clip_weight: float = 0.5
    itm_weight: float = 0.5
    easy_weight: float = 0.5
    min_remaining_ratio: float = 0.5
    curriculum_update_every: int = 2
    device: str = "auto"
    seeds: tuple = (0, 1, 2)

    def __post_init__(self):
        if self.model_type == "baseline" and (self.use_cross_attention or self.use_itm):
            raise ValueError("cross-attention / ITM require model_type='blip'")
        if self.use_itm and not self.use_cross_attention:
            raise ValueError("use_itm requires use_cross_attention (ITM trains the fused head)")


def build_model(cfg: ExperimentConfig, input_dim: int):
    if cfg.model_type == "blip":
        return ESPDTIBlipModel(
            input_dim=input_dim, hidden_dims=tuple(cfg.hidden_dims),
            dropout_rate=cfg.dropout_rate, projection_dim=cfg.projection_dim,
            clip_temperature=cfg.clip_temperature,
            use_cross_attention=cfg.use_cross_attention,
        )
    return ESPDTIModel(
        input_dim=input_dim, hidden_dims=tuple(cfg.hidden_dims),
        dropout_rate=cfg.dropout_rate, projection_dim=cfg.projection_dim,
        clip_temperature=cfg.clip_temperature,
    )


def _itm_hard_negative_loss(model, drug, protein):
    """CE on BLIP hard-negative mismatched pairs, all labelled non-interacting."""
    with torch.no_grad():
        de = model.drug_projector(drug)
        pe = model.protein_projector(protein)
        sim = model.logit_scale.exp() * (de @ pe.t())
    drug_idx, prot_idx = model.mine_hard_negatives(sim)
    out = model.forward_halves(drug[drug_idx], protein[prot_idx])
    target = torch.zeros(out["logits"].size(0), dtype=torch.long, device=out["logits"].device)
    return F.cross_entropy(out["logits"], target)


def train_one(datasets: dict, input_dim: int, cfg: ExperimentConfig, seed: int,
              *, verbose: bool = False):
    seed_everything(seed)
    device = resolve_device(cfg.device)
    train_ds = datasets["train"]
    model = build_model(cfg, input_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    pss = (ProgressiveSampleManager(train_ds, min_remaining_ratio=cfg.min_remaining_ratio, seed=seed)
           if cfg.use_curriculum else None)
    fd = input_dim // 2
    history = []

    for epoch in range(cfg.epochs):
        model.train()
        if pss is not None and epoch > 0 and epoch % cfg.curriculum_update_every == 0:
            pss.update_samples(model, device)
        indices = pss.get_training_indices() if pss is not None else list(range(len(train_ds)))
        remaining_ratio = len(indices) / len(train_ds)
        loader = DataLoader(Subset(train_ds, indices), batch_size=cfg.batch_size, shuffle=True)
        use_easy = pss is not None and remaining_ratio <= cfg.min_remaining_ratio

        agg = {"total": 0.0, "cls": 0.0, "clip": 0.0, "itm": 0.0, "easy": 0.0}
        nb = 0
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            cls = F.cross_entropy(out["logits"], y)
            loss = cls
            clip_v = itm_v = easy_v = 0.0

            if cfg.use_clip:
                clip = model.compute_clip_loss(out["similarity"])
                loss = loss + cfg.clip_weight * clip
                clip_v = clip.item()
            if cfg.use_itm:
                itm = _itm_hard_negative_loss(model, X[:, :fd], X[:, fd:])
                loss = loss + cfg.itm_weight * itm
                itm_v = itm.item()
            if use_easy:
                xe, ye, _, _ = pss.get_contrastive_batch(cfg.batch_size)
                if xe is not None:
                    eo = model(xe.to(device))
                    easy = F.cross_entropy(eo["logits"], ye.to(device))
                    loss = loss + cfg.easy_weight * easy
                    easy_v = easy.item()

            opt.zero_grad()
            loss.backward()
            opt.step()
            agg["total"] += loss.item(); agg["cls"] += cls.item()
            agg["clip"] += clip_v; agg["itm"] += itm_v; agg["easy"] += easy_v
            nb += 1

        nb = max(nb, 1)
        rec = {"epoch": epoch, "remaining_ratio": round(remaining_ratio, 3),
               **{f"loss_{k}": round(v / nb, 4) for k, v in agg.items()}}
        if "val" in datasets:
            rec["val"] = evaluate(model, datasets["val"], device)
        history.append(rec)
        if verbose:
            va = rec.get("val", {}).get("auroc", float("nan"))
            print(f"[{cfg.name} s{seed}] ep{epoch:2d} loss {rec['loss_total']:.3f} "
                  f"remain {remaining_ratio:.2f} valAUROC {va:.4f}")

    return model, history, device


def run_single(datasets: dict, input_dim: int, cfg: ExperimentConfig, seed: int,
               *, calibrate: bool = True, mc_passes: int = 0, verbose: bool = False):
    t0 = time.time()
    model, _, device = train_one(datasets, input_dim, cfg, seed, verbose=verbose)
    result = {"seed": seed, "train_seconds": round(time.time() - t0, 1)}
    if "test" in datasets:
        result["test"] = evaluate(model, datasets["test"], device)
        if calibrate:
            from torch.utils.data import DataLoader as _DL
            probs, labels = [], []
            model.eval()
            with torch.no_grad():
                for X, y in _DL(datasets["test"], batch_size=128):
                    p = torch.softmax(model(X.to(device))["logits"], dim=1)[:, 1]
                    probs.append(p.cpu().numpy()); labels.append(y.numpy())
            probs = np.concatenate(probs); labels = np.concatenate(labels)
            cal = expected_calibration_error(labels, probs)
            result["calibration"] = {"ece": cal["ece"], "mce": cal["mce"], "brier": cal["brier"]}
            result["reliability_bins"] = cal["bins"]
        if mc_passes > 0:
            mean, std, labs = mc_dropout_predict(model, datasets["test"], device, passes=mc_passes)
            result["mc_dropout"] = {
                "mean_predictive_std": float(std.mean()),
                "std_correct": float(std[(mean >= 0.5).astype(int) == labs].mean()),
                "std_wrong": float(std[(mean >= 0.5).astype(int) != labs].mean()),
            }
    return result, model


def _aggregate(results, keys=("auroc", "auprc", "f1", "mcc", "accuracy")):
    agg = {}
    for k in keys:
        vals = [r["test"][k] for r in results if "test" in r and not np.isnan(r["test"].get(k, np.nan))]
        if vals:
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}
    for ck in ("ece", "mce", "brier"):
        vals = [r["calibration"][ck] for r in results if "calibration" in r]
        if vals:
            agg[ck] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}
    return agg


def run_sweep(datasets: dict, input_dim: int, cfg: ExperimentConfig,
              *, calibrate: bool = True, mc_passes: int = 0, verbose: bool = False):
    """Run cfg across cfg.seeds; return dict(config, per_seed, aggregate)."""
    per_seed = []
    for seed in cfg.seeds:
        res, _ = run_single(datasets, input_dim, cfg, seed,
                            calibrate=calibrate, mc_passes=mc_passes, verbose=verbose)
        per_seed.append(res)
    return {"config": asdict(cfg), "per_seed": per_seed, "aggregate": _aggregate(per_seed)}
