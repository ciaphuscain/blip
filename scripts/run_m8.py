"""M8 driver: integrated generate → evaluate workflow with candidate reports.

Trains the generator (M6), then for each pocket samples candidates, decodes
them, evaluates them independently (M7), ranks, and writes a per-pocket report —
JSON (full detail + provenance) and Markdown (human-readable). Invalid candidates
and decode failures are kept and flagged; nothing is hidden (the M8 exit rule).

Reads PDB/SDF (untrusted) as data only; run with -I.

    python -I scripts/run_m8.py --pdb-dir <dir> \
        --ligands 1IEP:STI,3PBL:ETQ,4DKL:BF0,2RH1:CAU,1STP:BTN,3ERT:OHT \
        --ligand-sdf-dir <dir>/ligsdf --method flow --epochs 300 \
        --out docs/experiments/m8-runs/rcsb-demo.json

Honesty: still the 6-complex memorization regime; generated molecules are
single-bond connectivity graphs; docking is a validated geometric proxy. The
report shows the real (low) quality of generated candidates rather than hiding it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from esp_dti.dti_gen.generate import GenConfig, Generator
from esp_dti.dti_gen.represent import build_gen_example
from esp_dti.pipeline import report_to_markdown, run_generate_evaluate
from esp_dti.structural.parse import ligand_from_sdf, parse_pdb_file


def load_examples(pdb_dir, ligands, sdf_dir):
    lig_map = {}
    for tok in ligands.split(","):
        if ":" in tok:
            pid, res = tok.split(":", 1)
            lig_map[pid.upper()] = res.upper()
    examples = []
    for f in sorted(Path(pdb_dir).glob("*.pdb")):
        pid = f.stem.upper()
        res = lig_map.get(pid)
        sdf_mol = None
        if sdf_dir and res:
            p = Path(sdf_dir) / f"{res}.sdf"
            if p.exists():
                sdf_mol = ligand_from_sdf(str(p))
        ex = build_gen_example(parse_pdb_file(str(f), pdb_id=pid),
                               ligand_resname=res, sdf_mol=sdf_mol)
        if ex is not None:
            examples.append(ex)
            print(f"{pid}: ligand_atoms={ex.n_ligand} pocket_atoms={ex.n_pocket}")
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb-dir", required=True)
    ap.add_argument("--ligands", default="")
    ap.add_argument("--ligand-sdf-dir", default="")
    ap.add_argument("--method", default="flow", choices=["diffusion", "flow"])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--timesteps", type=int, default=100)
    ap.add_argument("--n-candidates", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/experiments/m8-runs/rcsb-demo.json")
    args = ap.parse_args()

    examples = load_examples(args.pdb_dir, args.ligands, args.ligand_sdf_dir)
    print(f"\n{len(examples)} examples\n")

    cfg = GenConfig(method=args.method, epochs=args.epochs, timesteps=args.timesteps,
                    seed=args.seed)
    gen = Generator(cfg)
    print(f"training generator (method={args.method})...")
    hist = gen.train(examples, verbose=True)

    reports = run_generate_evaluate(
        gen, examples, n_candidates=args.n_candidates, seed=args.seed,
        generator_meta={"method": args.method, "epochs": args.epochs,
                        "timesteps": args.timesteps, "final_train_loss": hist[-1]["loss"]})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([r.to_dict() for r in reports], indent=2, default=str))

    intro = (f"Generator method: **{args.method}**, {len(examples)} pockets, "
             f"{args.n_candidates} candidates each. Generated molecules are "
             "single-bond connectivity graphs; docking is a validated geometric "
             "proxy (not an affinity). Nothing hidden.")
    md = ["# M8 integrated pipeline — candidate reports", "", intro, ""]
    for r in reports:
        md.append(report_to_markdown(r))
        md.append("")
    md_path = out.with_suffix(".md")
    md_path.write_text("\n".join(md))

    # console summary
    print("\n=== SUMMARY (per pocket: best candidate + whether native beats generated) ===")
    for r in reports:
        best = r.candidates[0]
        native = next((c for c in r.candidates if c.source == "native"), None)
        gen_best = next((c for c in r.candidates if c.source == "generated"), None)
        print(f"{r.pocket_id}: conn-valid={r.generation_quality.get('validity_rate'):.2f} "
              f"top={best.cid}({best.source}) "
              f"native_rank={native.rank if native else '—'} "
              f"best_gen_rank={gen_best.rank if gen_best else '—'}")
    print(f"\nsaved: {out}\n       {md_path}")


if __name__ == "__main__":
    main()
