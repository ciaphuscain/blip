"""M5 driver: train the pocket-conditioned generative baseline on structural
examples, then reconstruct and sample, and evaluate the 3D structures.

Reads PDB/SDF (untrusted) as data only; run with -I.

    python -I scripts/run_m5.py --pdb-dir <dir> \
        --ligands 1IEP:STI,3PBL:ETQ,4DKL:BF0,2RH1:CAU,1STP:BTN,3ERT:OHT \
        --ligand-sdf-dir <dir>/ligsdf --epochs 300 \
        --out docs/experiments/m5-runs/rcsb-demo.json

Honesty: with a handful of complexes this is a memorization-regime pipeline
demonstration, not a trained generative model. It shows the model trains,
reconstructs real ligand geometry, and samples measurable, pocket-contained 3D
structures — the M5 exit criterion — with the data-scale caveat stated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from esp_dti.dti_gen.eval_gen import evaluate_samples
from esp_dti.dti_gen.generate import GenConfig, Generator
from esp_dti.dti_gen.represent import build_gen_example
from esp_dti.structural.parse import ligand_from_sdf, parse_pdb_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb-dir", required=True)
    ap.add_argument("--ligands", default="")
    ap.add_argument("--ligand-sdf-dir", default="")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--timesteps", type=int, default=100)
    ap.add_argument("--samples-per-pocket", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="docs/experiments/m5-runs/rcsb-demo.json")
    args = ap.parse_args()

    lig_map = {}
    for tok in args.ligands.split(","):
        if ":" in tok:
            pid, res = tok.split(":", 1)
            lig_map[pid.upper()] = res.upper()

    examples = []
    for f in sorted(Path(args.pdb_dir).glob("*.pdb")):
        pid = f.stem.upper()
        resname = lig_map.get(pid)
        sdf_mol = None
        if args.ligand_sdf_dir and resname:
            p = Path(args.ligand_sdf_dir) / f"{resname}.sdf"
            if p.exists():
                sdf_mol = ligand_from_sdf(str(p))
        ex = build_gen_example(parse_pdb_file(str(f), pdb_id=pid),
                               ligand_resname=resname, sdf_mol=sdf_mol)
        if ex is not None:
            examples.append(ex)
            print(f"{pid}: ligand_atoms={ex.n_ligand} pocket_atoms={ex.n_pocket}")
    print(f"\n{len(examples)} examples")

    cfg = GenConfig(epochs=args.epochs, timesteps=args.timesteps, device=args.device,
                    seed=args.seed)
    gen = Generator(cfg)
    print("training...")
    hist = gen.train(examples, verbose=True)

    # reconstruction vs. noise level: denoise a known ligand from several start_t.
    # Low noise should reconstruct tightly if the denoiser learned geometry; RMSD
    # should grow with the starting noise level.
    levels = sorted({max(1, int(f * args.timesteps)) for f in (0.1, 0.3, 0.5)})
    recon_by_level = {}
    for st in levels:
        rmsds = [gen.reconstruct(ex, start_t=st, seed=args.seed)[2] for ex in examples]
        recon_by_level[st] = rmsds
        print(f"  reconstruct @ t={st}/{args.timesteps}: mean RMSD "
              f"{np.mean(rmsds):.3f} A")
    recon = recon_by_level[levels[-1]]  # headline uses the hardest level

    # de novo sampling conditioned on each pocket
    all_samples, per_pocket = [], []
    for ex in examples:
        samples = [gen.sample(ex, seed=s) for s in range(args.samples_per_pocket)]
        all_samples += samples
        ev = evaluate_samples(samples, ex)
        ev["pdb_id"] = ex.pdb_id
        per_pocket.append(ev)

    overall = evaluate_samples(all_samples)
    overall["mean_reconstruction_rmsd"] = float(np.mean(recon))
    overall["reconstruction_rmsd_by_start_t"] = {
        str(st): float(np.mean(v)) for st, v in recon_by_level.items()}
    overall["mean_pocket_containment"] = float(
        np.mean([p["mean_pocket_containment"] for p in per_pocket
                 if "mean_pocket_containment" in p]))
    overall["final_train_loss"] = hist[-1]["loss"]

    result = {"n_examples": len(examples), "config": cfg.__dict__,
              "train_history_tail": hist[-5:], "reconstruction_rmsd_by_start_t": recon_by_level,
              "overall": overall, "per_pocket": per_pocket}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str))
    print("\n=== OVERALL ===")
    print(json.dumps(overall, indent=2))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
