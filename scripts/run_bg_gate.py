"""BG-gate experiment: does graph-first generation fix de-novo connectivity?

Trains the pocket-conditioned autoregressive graph generator (MGM core,
``esp_dti.dti_gen.graph_gen``) on the M12 scaffold-cold dataset and measures
de-novo generation quality on the held-out test pockets, head-to-head with the
M11/M12 coordinate-diffusion baseline (de-novo 0/102 connected).

The go/no-go question (approved BG0 plan): does de-novo ``connected_rate`` on the
scaffold-cold held-out set rise meaningfully above ~0? Graph-first generation makes
connectivity a construction guarantee, so the honest quality questions are RDKit
validity, uniqueness and novelty — all reported, negatives included.

CPU-first; ``--device auto`` uses CUDA/MPS when present. Nothing here is a
convergence run on CPU at n=52 — it validates the architecture and reports
small-scale evidence honestly (the M11/M12 honesty bar).

Usage:
    python -I scripts/run_bg_gate.py --device auto --epochs 300 --samples 6
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

from esp_dti.common.device import describe_compute
from esp_dti.dti_gen.bonds import decode_with_bonds
from esp_dti.dti_gen.dataset import audit_split, load_dataset, scaffold_split
from esp_dti.dti_gen.graph_gen import GEN_ELEMENTS, GraphGenConfig, GraphGenerator

RDLogger.DisableLog("rdApp.*")


def _connected(bm: np.ndarray) -> bool:
    n = bm.shape[0]
    if n == 0:
        return False
    adj = [np.nonzero(bm[i] > 0)[0].tolist() for i in range(n)]
    seen, stack = {0}, [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen) == n


def _canon(smiles: str | None) -> str | None:
    if not smiles:
        return None
    m = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(m, isomericSmiles=False) if m else None


def evaluate(gen: GraphGenerator, test, train, *, samples: int, seed0: int = 1000):
    """De-novo: sample `samples` molecules per held-out pocket; score honestly."""
    train_canon = {
        _canon(getattr(e, "smiles", None)) for e in train
    } - {None}
    n_total = n_connected = n_valid = 0
    valid_canon: list[str] = []
    sizes: list[int] = []
    elem_counter: Counter = Counter()
    examples_out = []
    s = seed0
    for pi, ex in enumerate(test):
        for _k in range(samples):
            s += 1
            type_idx, bm = gen.sample(ex, seed=s)
            n_total += 1
            sizes.append(len(type_idx))
            conn = _connected(bm)
            n_connected += int(conn)
            # real-validity: RDKit sanitize on the graph (dummy coords; graph-only)
            mol, flags = decode_with_bonds(
                type_idx, np.zeros((len(type_idx), 3)), bm,
                sanitize=True, valence_aware=False, largest_fragment=True,
            )
            bad = mol is None or any(
                f.startswith("sanitize_failed") or f == "no_valid_atoms" for f in flags
            )
            smi = None
            if not bad:
                n_valid += 1
                smi = Chem.MolToSmiles(mol, isomericSmiles=False)
                valid_canon.append(smi)
                for t in type_idx:
                    elem_counter[int(t)] += 1
            if _k == 0:
                examples_out.append({"pocket": getattr(ex, "pdb_id", f"test{pi}"),
                                     "n_atoms": len(type_idx),
                                     "connected": bool(conn), "smiles": smi})
    uniq = {_canon(s) for s in valid_canon} - {None}
    novel = uniq - train_canon
    return {
        "n_samples": n_total,
        "samples_per_pocket": samples,
        "n_pockets": len(test),
        "connected_rate": round(n_connected / max(n_total, 1), 4),
        "valid_rate": round(n_valid / max(n_total, 1), 4),
        "unique_rate_over_valid": round(len(uniq) / max(len(valid_canon), 1), 4),
        "novel_rate_over_valid": round(len(novel) / max(len(valid_canon), 1), 4),
        "n_connected": n_connected,
        "n_valid": n_valid,
        "n_unique_valid": len(uniq),
        "n_novel_valid": len(novel),
        "size_mean": round(float(np.mean(sizes)), 2) if sizes else 0.0,
        "size_std": round(float(np.std(sizes)), 2) if sizes else 0.0,
        "size_min": int(np.min(sizes)) if sizes else 0,
        "size_max": int(np.max(sizes)) if sizes else 0,
        "element_hist": {GEN_ELEMENTS[k - 1]: v for k, v in sorted(elem_counter.items())},
        "sample_molecules": examples_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/m12/cache.pkl")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/experiments/bg-gate-runs/run.json")
    ap.add_argument("--ckpt", default="")
    args = ap.parse_args()

    ds = load_dataset(args.cache)
    split = scaffold_split(ds, seed=args.seed)
    report = audit_split(ds, split)
    if not report.get("passed", False):
        raise SystemExit(f"LEAKAGE AUDIT FAILED — refusing to train: {report}")
    train = [ds[i] for i in split.train]
    test = [ds[i] for i in split.test]
    print(f"dataset={len(ds)}  train={len(train)}  test={len(test)}  audit=ok")

    cfg = GraphGenConfig(d_model=args.d_model, epochs=args.epochs,
                         device=args.device, seed=args.seed)
    gen = GraphGenerator(cfg)
    print(f"device={gen.device}  training {args.epochs} epochs ...")
    history = gen.train(train, verbose=True)

    denovo = evaluate(gen, test, train, samples=args.samples)
    print(f"\nde-novo: connected {denovo['n_connected']}/{denovo['n_samples']}"
          f" (rate {denovo['connected_rate']}),"
          f" valid {denovo['n_valid']}/{denovo['n_samples']} (rate {denovo['valid_rate']}),"
          f" unique/valid {denovo['unique_rate_over_valid']},"
          f" novel/valid {denovo['novel_rate_over_valid']}")

    out = {
        "experiment": "BG-gate: graph-first de-novo connectivity",
        "dataset": {"cache": args.cache, "n": len(ds),
                    "n_train": len(train), "n_test": len(test),
                    "split": "scaffold-cold", "audit": report},
        "config": {"d_model": args.d_model, "epochs": args.epochs,
                   "samples_per_pocket": args.samples, "seed": args.seed},
        "compute": describe_compute(),
        "train_final_loss": history[-1]["loss"],
        "baseline_diffusion_denovo": {
            "source": "docs/experiments/m12-report.md",
            "connected": "0/102", "connected_rate": 0.0,
        },
        "denovo": denovo,
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))
    print(f"wrote {outp}")
    if args.ckpt:
        gen.save(args.ckpt)
        print(f"saved checkpoint {args.ckpt}")


if __name__ == "__main__":
    main()
