"""Honest quality screen for the BG-gate samples.

Connectivity and valence-validity are *construction guarantees* of the graph-first
generator, so 102/102 connected + RDKit-valid overstates quality on its own. This
script regenerates the de-novo samples from the saved checkpoint and reports what
is *not* guaranteed: drug-likeness (QED), synthetic accessibility (SA), PAINS
alerts, and a strained/exotic-substructure screen (allenes/cumulenes, peroxides,
C=P, small-ring unsaturation). The point is to separate "valid" from "good" with
numbers, per the standing honesty rule.

Usage:
    python -I scripts/analyze_bg_gate.py \
        --ckpt data/bg-gate/graphgen-cpu-300.pt --samples 6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from rdkit import Chem, RDLogger

from esp_dti.dti_eval import chem as chemeval
from esp_dti.dti_eval import sa as saeval
from esp_dti.dti_gen.bonds import decode_with_bonds
from esp_dti.dti_gen.dataset import load_dataset, scaffold_split
from esp_dti.dti_gen.graph_gen import GraphGenerator

RDLogger.DisableLog("rdApp.*")

# strained / exotic patterns: RDKit-valid but rarely real drug matter
_EXOTIC = {
    "allene_or_cumulene": "[*]=[*]=[*]",
    "peroxide": "[OX2][OX2]",
    "C=P_phosphaalkene": "[#6]=[#15]",
    "three_membered_unsaturated": "[r3]=[r3]",
    "N-N-N_chain": "[NX3,NX2][NX3,NX2][NX3,NX2]",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/bg-gate/graphgen-cpu-300.pt")
    ap.add_argument("--cache", default="data/m12/cache.pkl")
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/experiments/bg-gate-runs/quality-cpu-300.json")
    args = ap.parse_args()

    exotic = {k: Chem.MolFromSmarts(v) for k, v in _EXOTIC.items()}
    ds = load_dataset(args.cache)
    split = scaffold_split(ds, seed=args.seed)
    test = [ds[i] for i in split.test]
    gen = GraphGenerator.load(args.ckpt)

    qeds: list[float] = []
    sas: list[float] = []
    n = n_qed = n_pains = n_exotic = n_clean = 0
    exotic_counts = {k: 0 for k in _EXOTIC}
    worst: list[str] = []
    s = 1000
    for ex in test:
        for _k in range(args.samples):
            s += 1
            type_idx, bm = gen.sample(ex, seed=s)
            mol, flags = decode_with_bonds(
                type_idx, np.zeros((len(type_idx), 3)), bm,
                sanitize=True, valence_aware=False, largest_fragment=True)
            if mol is None or any(f.startswith("sanitize_failed") or f == "no_valid_atoms"
                                  for f in flags):
                continue
            n += 1
            rep = chemeval.analyze(mol)
            if rep.qed is not None:
                qeds.append(rep.qed)
                n_qed += 1
            sv = saeval.synthetic_accessibility(mol) if saeval.available() else None
            if sv is not None:
                sas.append(sv)
            pains = bool(rep.pains_alerts)
            n_pains += int(pains)
            hits = [k for k, patt in exotic.items() if patt is not None and mol.HasSubstructMatch(patt)]
            for k in hits:
                exotic_counts[k] += 1
            if hits:
                n_exotic += 1
                if len(worst) < 12:
                    worst.append(f"{Chem.MolToSmiles(mol)}  <- {','.join(hits)}")
            elif not pains:
                n_clean += 1

    out = {
        "experiment": "BG-gate quality screen (valid != good)",
        "n_valid_scored": n,
        "qed": {"n": n_qed,
                "median": round(median(qeds), 3) if qeds else None,
                "mean": round(float(np.mean(qeds)), 3) if qeds else None,
                "max": round(max(qeds), 3) if qeds else None},
        "sa_score": ({"n": len(sas), "median": round(median(sas), 2),
                      "note": "1 (easy) .. 10 (hard); Ertl & Schuffenhauer"}
                     if sas else {"n": 0, "note": saeval.load_error() or "unavailable"}),
        "pains_alert_rate": round(n_pains / max(n, 1), 3),
        "exotic_substructure_rate": round(n_exotic / max(n, 1), 3),
        "exotic_counts": exotic_counts,
        "clean_rate_no_pains_no_exotic": round(n_clean / max(n, 1), 3),
        "examples_flagged": worst,
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()
