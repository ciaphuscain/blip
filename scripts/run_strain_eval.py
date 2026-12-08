"""C2 / BG7 evidence: does the strain constraint reduce the exotic-motif rate?

Uses the committed BG-gate graph generator checkpoint to sample de-novo molecules on
the scaffold-cold held-out pockets, unconstrained (:meth:`GraphGenerator.sample`, the
BG-gate baseline) vs constrained (:meth:`sample_constrained`, which rejects strained/
exotic graphs), and reports the exotic rate for each. Honest: the constraint trades
coverage for plausibility; the real delta is reported whatever it is.

Usage:
    python -I scripts/run_strain_eval.py --ckpt data/bg-gate/graphgen-cpu-300.pt \
        --samples 6 --out docs/experiments/bg-gate-runs/strain-cpu.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import RDLogger

from esp_dti.dti_gen.bonds import decode_with_bonds
from esp_dti.dti_gen.chem_filters import exotic_hits
from esp_dti.dti_gen.dataset import load_dataset, scaffold_split
from esp_dti.dti_gen.graph_gen import GraphGenerator

RDLogger.DisableLog("rdApp.*")


def _exotic_of(type_idx, bm):
    if len(type_idx) == 0:
        return None  # empty draw: not scored as valid
    mol, flags = decode_with_bonds(type_idx, np.zeros((len(type_idx), 3)), bm,
                                   sanitize=True, valence_aware=False,
                                   largest_fragment=True)
    if mol is None or any(f.startswith("sanitize_failed") or f == "no_valid_atoms"
                          for f in flags):
        return None
    return exotic_hits(mol)


def _rate(gen, test, *, samples, constrained, seed0=1000):
    n = exotic = 0
    s = seed0
    for ex in test:
        for _k in range(samples):
            s += 1
            if constrained:
                ti, bm = gen.sample_constrained(ex, seed=s, max_tries=8)
            else:
                ti, bm = gen.sample(ex, seed=s)
            hits = _exotic_of(ti, bm)
            if hits is None:
                continue
            n += 1
            exotic += int(bool(hits))
    return {"n_valid": n, "n_exotic": exotic,
            "exotic_rate": round(exotic / max(n, 1), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/bg-gate/graphgen-cpu-300.pt")
    ap.add_argument("--cache", default="data/m12/cache.pkl")
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/experiments/bg-gate-runs/strain-cpu.json")
    args = ap.parse_args()

    ds = load_dataset(args.cache)
    test = [ds[i] for i in scaffold_split(ds, seed=args.seed).test]
    gen = GraphGenerator.load(args.ckpt)

    base = _rate(gen, test, samples=args.samples, constrained=False)
    cons = _rate(gen, test, samples=args.samples, constrained=True)
    out = {
        "experiment": "C2/BG7 strain constraint: exotic-rate before/after",
        "checkpoint": args.ckpt,
        "samples_per_pocket": args.samples,
        "unconstrained": base,
        "constrained": cons,
        "absolute_reduction": round(base["exotic_rate"] - cons["exotic_rate"], 4),
        "note": "Constrained rejection-samples away strained/exotic motifs "
                "(chem_filters). Trades coverage for plausibility; baseline preserved.",
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"wrote {outp}")


if __name__ == "__main__":
    main()
