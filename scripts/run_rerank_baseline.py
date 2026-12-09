"""Plan Part B step 2: reranking baseline on the held-out split.

For each held-out pocket, sample a pool from the trained graph generator, score the valid
connected candidates with the independent dti_eval panel, and compare the top-k (Pareto
then composite) against the whole pool on the measurable criteria in
`esp_dti.dti_gen.criteria`.

This is SELECTION from the generator's own output, not learned generation. The report
states both pass rates so the difference is visible. Small-scale CPU run; not a
convergence run.

Usage:
    python -I scripts/run_rerank_baseline.py --ckpt data/bg-gate/graphgen-cpu-300.pt \
        --cache data/m12/cache.pkl --n 32 --k 5 --out docs/experiments/usefulness-runs/rerank-cpu.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from esp_dti.common.device import describe_compute
from esp_dti.dti_gen.criteria import Criteria, rerank_for_pocket
from esp_dti.dti_gen.dataset import load_dataset, scaffold_split
from esp_dti.dti_gen.graph_gen import GraphGenerator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/bg-gate/graphgen-cpu-300.pt")
    ap.add_argument("--cache", default="data/m12/cache.pkl")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=32, help="pool size per pocket")
    ap.add_argument("--k", type=int, default=5, help="top-k kept per pocket")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/experiments/usefulness-runs/rerank-cpu.json")
    args = ap.parse_args()

    ds = load_dataset(args.cache)
    split = scaffold_split(ds, seed=args.seed)
    test = [ds[i] for i in split.test]
    gg = GraphGenerator.load(args.ckpt, device=args.device)
    criteria = Criteria()

    per_pocket = []
    pool_pass = pool_n = 0
    topk_pass = topk_n = 0
    for ex in test:
        r = rerank_for_pocket(gg, ex, n=args.n, seed=args.seed, k=args.k, criteria=criteria)
        p = r["pool"]
        pool_n += p["n"]
        pool_pass += round(p["pass_rate"] * p["n"])
        if r["top_k"]:
            topk_n += r["top_k"]
            topk_pass += sum(1 for row in r["top_k_rows"] if criteria.check(row))
        per_pocket.append({"pocket": getattr(ex, "id", None), "pool": p,
                           "top_k": r["top_k"], "top_k_pass_rate": r["top_k_pass_rate"]})

    out = {
        "experiment": "Part B step 2: reranking baseline (selection, not learned generation)",
        "checkpoint": args.ckpt,
        "dataset": {"cache": args.cache, "n_test_pockets": len(test), "split": "scaffold-cold"},
        "config": {"pool_per_pocket": args.n, "k": args.k, "seed": args.seed,
                   "criteria": criteria.__dict__},
        "aggregate": {
            "pool_draws": pool_n,
            "pool_pass_rate": round(pool_pass / max(pool_n, 1), 4),
            "top_k_candidates": topk_n,
            "top_k_pass_rate": round(topk_pass / max(topk_n, 1), 4) if topk_n else None,
        },
        "per_pocket": per_pocket,
        "compute": describe_compute(),
        "not_a_convergence_run": True,
        "caveat": ("Top-k is selected from the same generator's pool by the criteria-aligned "
                   "composite. The difference between top-k and pool rates describes the "
                   "ranking, not an improvement in the generator."),
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))
    a = out["aggregate"]
    print(f"pool draws={a['pool_draws']} pool_pass={a['pool_pass_rate']} "
          f"top_k={a['top_k_candidates']} top_k_pass={a['top_k_pass_rate']}")
    print(f"wrote {outp}")


if __name__ == "__main__":
    main()
