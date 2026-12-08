"""ESM-2 protein embeddings with on-disk cache (M2).

The reference extracts ESM-2 residue embeddings, mean-pools over residues, then
TRUNCATES to the target feature width (it is not a learned projection). We keep
that behaviour, with two fidelity fixes documented in featurize.py (stable cache
keys; train-only standardization).

Backend selection and network reality in this environment:
  * fair-esm downloads weights from ``dl.fbaipublicfiles.com``, which is blocked
    here (403 from the egress proxy), so we load ESM-2 from HuggingFace
    (``facebook/esm2_*``). HuggingFace's newer Xet storage host
    (``cas-server.xethub.hf.co``) is ALSO blocked here, so we set
    ``HF_HUB_DISABLE_XET=1`` to force the classic (allowed) LFS download path.
    Weights are cached by transformers; embeddings are cached by us.
  * All compute runs on the resolved device (CPU by default). GPU only changes
    speed and the feasible model size, never whether embeddings exist —
    consistent with the CPU-mandatory principle. The default is the smallest
    ESM-2 (``esm2_t6_8M_UR50D``, 320-d) for CPU feasibility; the paper used a
    larger variant. Pick a bigger model on GPU via ``model_name``.

This module is imported lazily (only when protein_backend="esm"); the simple
backend never touches transformers or the network.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import ClassVar

import numpy as np

# HuggingFace Xet storage host is blocked by the egress proxy here; force the
# classic LFS download path, which is allowed. Set before transformers imports.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# Short name -> HuggingFace id. fair-esm names map to facebook/<name>.
_HF_IDS = {
    "esm2_t6_8M_UR50D": "facebook/esm2_t6_8M_UR50D",
    "esm2_t12_35M_UR50D": "facebook/esm2_t12_35M_UR50D",
    "esm2_t30_150M_UR50D": "facebook/esm2_t30_150M_UR50D",
    "esm2_t33_650M_UR50D": "facebook/esm2_t33_650M_UR50D",
}

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "esp_dti" / "esm"
_MAX_RESIDUES = 1022  # ESM-2 context minus BOS/EOS


def _hf_id(model_name: str) -> str:
    if model_name.startswith("facebook/"):
        return model_name
    return _HF_IDS.get(model_name, f"facebook/{model_name}")


def _cache_key(seq: str, model_name: str, target_dim: int) -> str:
    payload = json.dumps([model_name, target_dim, seq], separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


class _ESMEncoder:
    """Lazy singleton-ish wrapper around a HuggingFace ESM-2 model."""

    _cache: ClassVar[dict] = {}

    def __init__(self, model_name: str, device: str = "cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        hf_id = _hf_id(model_name)
        if hf_id not in self._cache:
            tok = AutoTokenizer.from_pretrained(hf_id)
            model = AutoModel.from_pretrained(hf_id)
            model.eval()
            self._cache[hf_id] = (tok, model)
        self.tokenizer, self.model = self._cache[hf_id]
        self.model = self.model.to(device)
        self.device = device
        self._torch = torch

    def embed(self, seq: str) -> np.ndarray:
        torch = self._torch
        seq = (seq or "")[:_MAX_RESIDUES]
        if not seq:
            return np.zeros(self.model.config.hidden_size, dtype=np.float64)
        enc = self.tokenizer(seq, return_tensors="pt", add_special_tokens=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self.model(**enc)
        # mean-pool residues, excluding BOS/EOS via the attention mask
        hidden = out.last_hidden_state[0]  # (L, H)
        mask = enc["attention_mask"][0].bool()
        mask[0] = False
        if mask.sum() > 1:
            mask[mask.nonzero()[-1]] = False  # drop EOS
        pooled = hidden[mask].mean(dim=0)
        return pooled.cpu().numpy().astype(np.float64)

    def embed_residues(self, seq: str) -> np.ndarray:
        """Per-residue embeddings (L, H), BOS/EOS removed — the token stream for
        token-level multimodal fusion. Mean-pooling this over L recovers ``embed``."""
        torch = self._torch
        seq = (seq or "")[:_MAX_RESIDUES]
        if not seq:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float64)
        enc = self.tokenizer(seq, return_tensors="pt", add_special_tokens=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self.model(**enc)
        hidden = out.last_hidden_state[0]  # (L, H) incl. BOS/EOS
        mask = enc["attention_mask"][0].bool()
        mask[0] = False
        if mask.sum() > 1:
            mask[mask.nonzero()[-1]] = False  # drop EOS
        return hidden[mask].cpu().numpy().astype(np.float64)


def esm_residue_embedding(seq: str, *, model_name: str = "esm2_t6_8M_UR50D",
                          device: str = "cpu") -> np.ndarray:
    """Residue-level ESM-2 embedding (L, H) for one sequence. Not disk-cached (the
    matrices are larger and used in fusion, not the pooled prediction path)."""
    return _ESMEncoder(model_name, device=device).embed_residues(seq)


def esm_protein_matrix(
    seqs,
    *,
    target_dim: int = 512,
    model_name: str = "esm2_t6_8M_UR50D",
    device: str = "cpu",
    cache_dir: str | Path | None = None,
) -> np.ndarray:
    """ESM-2 mean-pooled embeddings, truncated/padded to target_dim, with disk cache."""
    cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)

    rows, to_compute = [None] * len(seqs), []
    for i, seq in enumerate(seqs):
        key = _cache_key(str(seq), model_name, target_dim)
        f = cache_dir / f"{key}.npy"
        if f.exists():
            rows[i] = np.load(f)
        else:
            to_compute.append((i, str(seq), f))

    if to_compute:
        encoder = _ESMEncoder(model_name, device=device)
        for i, seq, f in to_compute:
            emb = encoder.embed(seq)
            if len(emb) >= target_dim:
                vec = emb[:target_dim]
            else:
                vec = np.concatenate([emb, np.zeros(target_dim - len(emb))])
            np.save(f, vec)
            rows[i] = vec

    return np.vstack(rows)
