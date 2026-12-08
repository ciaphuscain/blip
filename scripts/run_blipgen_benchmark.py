"""C3 / BG10-BG11: run the head-to-head de-novo generation benchmark.

One scaffold-cold split (leakage-audited), train each model, score all on identical
metrics (connected/valid/unique/novel + independent QED/SA/PAINS). Models:
  * graph-first (`GraphGenerator`) — unconstrained and strain-constrained (C2);
  * coordinate diffusion with bonds (`Generator(method="bonds")`) — the M11/M12
    baseline, decoded by its native geometry-connectivity path.

Small-scale, CPU, one seed — not a convergence run. Writes a comparison JSON + prints
a table.

Usage:
    python -I scripts/run_blipgen_benchmark.py --device auto \
        --graph-epochs 300 --diff-epochs 400 --samples 6 \
        --out docs/experiments/blipgen-benchmark-runs/run-cpu.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from esp_dti.common.device import describe_compute
from esp_dti.dti_gen.benchmark import (
    diffusion_samples,
    graph_samples,
    score_samples,
    train_canon_set,
)
from esp_dti.dti_gen.dataset import audit_split, load_dataset, scaffold_split
from esp_dti.dti_gen.generate import GenConfig, Generator
from esp_dti.dti_gen.graph_gen import GraphGenConfig, GraphGenerator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/m12/cache.pkl")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--graph-epochs", type=int, default=300)
    ap.add_argument("--diff-epochs", type=int, default=400)
    ap.add_argument("--diff-timesteps", type=int, default=500)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/experiments/blipgen-benchmark-runs/run.json")
    args = ap.parse_args()

    ds = load_dataset(args.cache)
    split = scaffold_split(ds, seed=args.seed)
    report = audit_split(ds, split)
    if not report.get("passed", False):
        raise SystemExit(f"LEAKAGE AUDIT FAILED: {report}")
    train = [ds[i] for i in split.train]
    test = [ds[i] for i in split.test]
    tcanon = train_canon_set(train)
    print(f"train={len(train)} test={len(test)} audit=ok")

    models = {}

    print("training graph-first generator ...")
    gg = GraphGenerator(GraphGenConfig(epochs=args.graph_epochs, device=args.device,
                                       seed=args.seed))
    gg.train(train)
    models["graph_first"] = score_samples(
        graph_samples(gg, test, samples=args.samples), tcanon)
    models["graph_first_strain_constrained"] = score_samples(
        graph_samples(gg, test, samples=args.samples, constrained=True), tcanon)

    print("training coordinate-diffusion (bonds) baseline ...")
    gen = Generator(GenConfig(method="bonds", epochs=args.diff_epochs,
                              timesteps=args.diff_timesteps, device=args.device,
                              seed=args.seed))
    gen.train(train)
    models["diffusion_bonds"] = score_samples(
        diffusion_samples(gen, test, samples=args.samples), tcanon)

    out = {
        "experiment": "C3/BG10 head-to-head de-novo generation benchmark",
        "dataset": {"cache": args.cache, "n_train": len(train), "n_test": len(test),
                    "split": "scaffold-cold", "audit": report},
        "config": {"graph_epochs": args.graph_epochs, "diff_epochs": args.diff_epochs,
                   "diff_timesteps": args.diff_timesteps, "samples_per_pocket": args.samples,
                   "seed": args.seed},
        "compute": describe_compute(),
        "not_a_convergence_run": True,
        "models": models,
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))

    # table
    cols = ["connected_rate", "valid_rate", "unique_rate_over_valid",
            "novel_rate_over_valid", "qed_median", "sa_median", "pains_rate"]
    print(f"\n{'model':<34}" + "".join(f"{c[:12]:>13}" for c in cols))
    for name, m in models.items():
        print(f"{name:<34}" + "".join(f"{m[c]!s:>13}" for c in cols))
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()
