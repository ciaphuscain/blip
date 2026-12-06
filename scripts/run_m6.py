"""M6 driver: improved conditional generation + evidence.

Runs, on the same data and architecture, a head-to-head of two generative
formulations (DDPM diffusion vs. rectified flow matching) and produces the M6
evidence:

  1. reconstruction-vs-noise curves for each method;
  2. de novo sampling evaluated under BOTH decoders (M5 geometry perception vs.
     the M6 valence-aware decoder) so the validity gain is measurable, plus the
     size prior driving atom counts;
  3. the pocket-conditioning counterfactual: noise each ligand, denoise it under
     every pocket holding the noise fixed, and compare RMSD when conditioned on
     the correct pocket (self) vs. a wrong one (cross). A self < cross gap is
     direct evidence that changing the pocket changes the output.

Reads PDB/SDF (untrusted) as data only; run with -I.

    python -I scripts/run_m6.py --pdb-dir <dir> \
        --ligands 1IEP:STI,3PBL:ETQ,4DKL:BF0,2RH1:CAU,1STP:BTN,3ERT:OHT \
        --ligand-sdf-dir <dir>/ligsdf --epochs 300 \
        --out docs/experiments/m6-runs/rcsb-demo.json

Honesty: still the 6-complex memorization regime (all the structural data M4
ingested here). This validates the M6 machinery and measures the conditioning
effect; it is not a trained, generalizing generator. Corpus scale is gated on
blocked data hosts, not on this code.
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


def load_examples(pdb_dir, ligands, sdf_dir):
    lig_map = {}
    for tok in ligands.split(","):
        if ":" in tok:
            pid, res = tok.split(":", 1)
            lig_map[pid.upper()] = res.upper()
    examples = []
    for f in sorted(Path(pdb_dir).glob("*.pdb")):
        pid = f.stem.upper()
        resname = lig_map.get(pid)
        sdf_mol = None
        if sdf_dir and resname:
            p = Path(sdf_dir) / f"{resname}.sdf"
            if p.exists():
                sdf_mol = ligand_from_sdf(str(p))
        ex = build_gen_example(parse_pdb_file(str(f), pdb_id=pid),
                               ligand_resname=resname, sdf_mol=sdf_mol)
        if ex is not None:
            examples.append(ex)
            print(f"{pid}: ligand_atoms={ex.n_ligand} pocket_atoms={ex.n_pocket}")
    return examples


def reconstruction_curve(gen, examples, timesteps, seed):
    levels = sorted({max(1, int(f * timesteps)) for f in (0.1, 0.3, 0.5)})
    out = {}
    for st in levels:
        rmsds = [gen.reconstruct(ex, start_t=st, seed=seed)[2] for ex in examples]
        out[str(st)] = float(np.mean(rmsds))
    return out


def counterfactual(gen, examples, timesteps, seed):
    """RMSD matrix: row = ligand noised, col = conditioning pocket. Noise is held
    fixed across columns (same seed), so a low diagonal vs. high off-diagonal is
    the pocket-conditioning signal. Uses a moderately high start_t so the init is
    substantially corrupted and the pocket drives the result."""
    st = max(1, int(0.6 * timesteps))
    n = len(examples)
    mat = np.zeros((n, n))
    for i, lig in enumerate(examples):
        for j, pk in enumerate(examples):
            mat[i, j] = gen.reconstruct_cross(lig, pk, start_t=st, seed=seed)[2]
    diag = np.diag(mat)
    off = mat[~np.eye(n, dtype=bool)].reshape(n, n - 1)
    # fraction of ligands whose correct pocket gives the lowest RMSD
    best_is_self = float(np.mean([mat[i].argmin() == i for i in range(n)]))
    return {
        "start_t": st,
        "rmsd_matrix": mat.tolist(),
        "pdb_ids": [e.pdb_id for e in examples],
        "mean_self_rmsd": float(diag.mean()),
        "mean_cross_rmsd": float(off.mean()),
        "self_minus_cross": float(diag.mean() - off.mean()),
        "frac_correct_pocket_best": best_is_self,
    }


def run_method(method, examples, args):
    print(f"\n=== method: {method} ===")
    cfg = GenConfig(method=method, epochs=args.epochs, timesteps=args.timesteps,
                    device=args.device, seed=args.seed)
    gen = Generator(cfg)
    hist = gen.train(examples, verbose=True)

    recon = reconstruction_curve(gen, examples, args.timesteps, args.seed)
    print(f"  reconstruction RMSD by start_t: {recon}")

    all_samples, per_pocket = [], []
    for ex in examples:
        samples = [gen.sample(ex, use_size_prior=True, seed=s)
                   for s in range(args.samples_per_pocket)]
        all_samples += samples
        ev = evaluate_samples(samples, ex)
        ev["pdb_id"] = ex.pdb_id
        per_pocket.append(ev)
    overall = evaluate_samples(all_samples)
    overall["mean_pocket_containment"] = float(np.mean(
        [p["mean_pocket_containment"] for p in per_pocket
         if "mean_pocket_containment" in p]))

    cf = counterfactual(gen, examples, args.timesteps, args.seed)
    print(f"  conditioning: self={cf['mean_self_rmsd']:.3f} "
          f"cross={cf['mean_cross_rmsd']:.3f} "
          f"gap={cf['self_minus_cross']:.3f} "
          f"correct-best={cf['frac_correct_pocket_best']:.2f}")
    print(f"  validity: valence={overall['validity_rate']:.2f} "
          f"perceive={overall['validity_rate_perceive']:.2f}")

    return {
        "config": cfg.__dict__,
        "final_train_loss": hist[-1]["loss"],
        "train_history_tail": hist[-5:],
        "reconstruction_rmsd_by_start_t": recon,
        "overall": overall,
        "per_pocket": per_pocket,
        "pocket_conditioning_counterfactual": cf,
        "size_prior": gen.size_prior.as_dict(),
    }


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
    ap.add_argument("--out", default="docs/experiments/m6-runs/rcsb-demo.json")
    args = ap.parse_args()

    examples = load_examples(args.pdb_dir, args.ligands, args.ligand_sdf_dir)
    print(f"\n{len(examples)} examples")

    methods = {m: run_method(m, examples, args) for m in ("diffusion", "flow")}

    result = {"n_examples": len(examples), "methods": methods}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str))
    print(f"\nsaved: {out}")

    print("\n=== SUMMARY ===")
    for m, r in methods.items():
        cf = r["pocket_conditioning_counterfactual"]
        ov = r["overall"]
        print(f"{m:10s} loss={r['final_train_loss']:.3f} "
              f"recon@0.5={r['reconstruction_rmsd_by_start_t'][max(r['reconstruction_rmsd_by_start_t'])]:.2f} "
              f"valid(valence)={ov['validity_rate']:.2f} "
              f"contain={ov['mean_pocket_containment']:.2f} "
              f"self-cross={cf['self_minus_cross']:+.2f} "
              f"correct-best={cf['frac_correct_pocket_best']:.2f}")


if __name__ == "__main__":
    main()
