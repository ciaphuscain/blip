"""M9 driver: consolidated evidence — baselines, generalization, perf, uncertainty.

Four experiments, all CPU, each producing numbers that back (or temper) a claim:

  1. Baseline comparison — native vs. trained generator vs. random-cloud null, on
     the same evaluator metrics. Does the generator beat noise?
  2. Leave-one-pocket-out generalization — train on 5, reconstruct the held-out
     ligand; compare to reconstructing a training ligand. At 6 complexes this
     measures overfitting, reported honestly.
  3. CPU performance — training (per epoch), sampling (per candidate), evaluation
     (per candidate) wall-clock. GPU unavailable here (noted).
  4. Sampling uncertainty — spread of per-candidate metrics across seeds.

Reads PDB/SDF (untrusted) as data only; run with -I.

    python -I scripts/run_m9.py --pdb-dir <dir> \
        --ligands 1IEP:STI,3PBL:ETQ,4DKL:BF0,2RH1:CAU,1STP:BTN,3ERT:OHT \
        --ligand-sdf-dir <dir>/ligsdf --out docs/experiments/m9-runs/rcsb-demo.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from esp_dti.dti_eval import chem as chem_mod
from esp_dti.dti_eval import sa as sa_mod
from esp_dti.dti_eval.docking import PocketSpec, build_validated_proxy
from esp_dti.dti_gen.baselines import RandomCloudGenerator, leave_one_out
from esp_dti.dti_gen.eval_gen import geometry_metrics, pocket_containment
from esp_dti.dti_gen.generate import GenConfig, Generator
from esp_dti.dti_gen.represent import (
    LIGAND_ELEMENTS,
    POCKET_ELEMENTS,
    build_gen_example,
    decode_to_mol_valence,
)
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
    return examples


def _elements(type_idx):
    return [LIGAND_ELEMENTS[int(t)] for t in type_idx]


def _pocket_spec(ex):
    return PocketSpec(np.asarray(ex.pocket_coords, dtype=float),
                      [POCKET_ELEMENTS[int(t)] for t in ex.pocket_types])


def score_candidate(coords, types, ex, pocket, proxy, *, native_smiles=None):
    """Metrics for one candidate: geometric (docking proxy, clash, containment)
    + chemical (connectivity-valid, QED, SA)."""
    g = geometry_metrics(coords)
    dock = proxy.score(coords, _elements(types), pocket)
    contain = pocket_containment(coords, ex)
    if native_smiles is not None:
        rep = chem_mod.analyze(native_smiles)
        valid, qed = rep.valid, rep.qed
        from rdkit import Chem
        mol = Chem.MolFromSmiles(rep.smiles) if rep.valid else None
    else:
        mol, flags = decode_to_mol_valence(types, coords)
        valid = mol is not None and not any("failed" in f for f in flags)
        rep = chem_mod.analyze(mol) if valid else None
        qed = rep.qed if rep and rep.valid else None
    sa = sa_mod.synthetic_accessibility(mol) if mol is not None else None
    return {"docking": dock, "clash_rate": g["clash_rate"], "containment": contain,
            "valid": bool(valid), "qed": qed, "sa": sa}


def _agg(rows):
    def m(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None
    return {"n": len(rows), "valid_rate": round(float(np.mean([r["valid"] for r in rows])), 4),
            "mean_docking": m("docking"), "mean_clash_rate": m("clash_rate"),
            "mean_containment": m("containment"), "mean_qed": m("qed"),
            "mean_sa": m("sa")}


def experiment_baselines(gen, examples, proxy, k, seed):
    rng_base = RandomCloudGenerator()
    native, model, random_cloud = [], [], []
    for ex in examples:
        pocket = _pocket_spec(ex)
        native.append(score_candidate(ex.ligand_coords, ex.ligand_types, ex, pocket,
                                       proxy, native_smiles=ex.smiles))
        for s in range(k):
            mc, mt = gen.sample(ex, use_size_prior=True, seed=seed + s)
            model.append(score_candidate(mc, mt, ex, pocket, proxy))
            rc, rt = rng_base.sample(ex, seed=seed + s)
            random_cloud.append(score_candidate(rc, rt, ex, pocket, proxy))
    return {"native": _agg(native), "generator": _agg(model),
            "random_cloud": _agg(random_cloud)}


def experiment_generalization(examples, cfg, start_frac, seed):
    st = max(1, int(start_frac * cfg.timesteps))
    held, train_ref = [], []
    for i, train, ho in leave_one_out(examples):
        g = Generator(cfg)
        g.train(train)
        held.append(g.reconstruct(ho, start_t=st, seed=seed)[2])
        train_ref.append(g.reconstruct(train[0], start_t=st, seed=seed)[2])
        print(f"  LOO {ho.pdb_id}: held_out_rmsd={held[-1]:.3f} "
              f"train_ref_rmsd={train_ref[-1]:.3f}")
    return {"start_t": st, "mean_heldout_rmsd": round(float(np.mean(held)), 4),
            "mean_train_reconstruction_rmsd": round(float(np.mean(train_ref)), 4),
            "per_heldout": {examples[i].pdb_id: round(held[i], 4)
                            for i in range(len(examples))},
            "note": "6 complexes: measures overfitting, not true generalization"}


def experiment_perf(gen_cfg, examples, proxy, seed):
    cfg = GenConfig(**{**gen_cfg.__dict__, "epochs": 30})
    g = Generator(cfg)
    t0 = time.perf_counter()
    g.train(examples)
    train_s = time.perf_counter() - t0
    ex = examples[0]
    t0 = time.perf_counter()
    mc, mt = g.sample(ex, use_size_prior=True, seed=seed)
    sample_s = time.perf_counter() - t0
    pocket = _pocket_spec(ex)
    t0 = time.perf_counter()
    score_candidate(mc, mt, ex, pocket, proxy)
    eval_s = time.perf_counter() - t0
    return {"device": "cpu", "gpu_available": False,
            "train_sec_per_epoch": round(train_s / cfg.epochs, 4),
            "sample_sec_per_candidate": round(sample_s, 4),
            "eval_sec_per_candidate": round(eval_s, 4),
            "note": "GPU not available in this environment; would change speed only"}


def experiment_uncertainty(gen, examples, proxy, k, seed):
    per = {}
    for ex in examples:
        pocket = _pocket_spec(ex)
        rows = []
        for s in range(k):
            coords, types = gen.sample(ex, use_size_prior=True, seed=seed + s)
            rows.append(score_candidate(coords, types, ex, pocket, proxy))
        docks = [r["docking"] for r in rows]
        per[ex.pdb_id] = {"docking_mean": round(float(np.mean(docks)), 4),
                          "docking_std": round(float(np.std(docks)), 4)}
    allstd = [v["docking_std"] for v in per.values()]
    return {"k_seeds": k, "mean_docking_std_across_pockets": round(float(np.mean(allstd)), 4),
            "per_pocket": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb-dir", required=True)
    ap.add_argument("--ligands", default="")
    ap.add_argument("--ligand-sdf-dir", default="")
    ap.add_argument("--method", default="flow", choices=["diffusion", "flow"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--loo-epochs", type=int, default=120)
    ap.add_argument("--timesteps", type=int, default=100)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/experiments/m9-runs/rcsb-demo.json")
    args = ap.parse_args()

    examples = load_examples(args.pdb_dir, args.ligands, args.ligand_sdf_dir)
    print(f"{len(examples)} examples")
    complexes = [{"pdb_id": e.pdb_id, "lig_coords": e.ligand_coords,
                  "lig_elements": _elements(e.ligand_types),
                  "pocket": _pocket_spec(e)} for e in examples]
    proxy = build_validated_proxy(complexes, seed=args.seed)
    print(f"docking proxy validated: {proxy.validated}")

    cfg = GenConfig(method=args.method, epochs=args.epochs, timesteps=args.timesteps,
                    seed=args.seed)
    print(f"training main generator (method={args.method}, epochs={args.epochs})...")
    main_gen = Generator(cfg)
    main_gen.train(examples)

    print("experiment 1: baselines (native vs generator vs random)...")
    baselines = experiment_baselines(main_gen, examples, proxy, args.k, args.seed)
    print("experiment 2: leave-one-pocket-out generalization...")
    loo_cfg = GenConfig(method=args.method, epochs=args.loo_epochs,
                        timesteps=args.timesteps, seed=args.seed)
    generalization = experiment_generalization(examples, loo_cfg, 0.4, args.seed)
    print("experiment 3: CPU performance...")
    perf = experiment_perf(cfg, examples, proxy, args.seed)
    print("experiment 4: sampling uncertainty...")
    uncertainty = experiment_uncertainty(main_gen, examples, proxy, args.k, args.seed)

    result = {"n_examples": len(examples), "method": args.method,
              "docking_validated": proxy.validated,
              "baselines": baselines, "generalization": generalization,
              "performance": perf, "uncertainty": uncertainty}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str))

    print("\n=== EVIDENCE SUMMARY ===")
    b = baselines
    print(f"baselines docking (higher=better): native={b['native']['mean_docking']} "
          f"generator={b['generator']['mean_docking']} random={b['random_cloud']['mean_docking']}")
    print(f"baselines clash (lower=better): native={b['native']['mean_clash_rate']} "
          f"generator={b['generator']['mean_clash_rate']} random={b['random_cloud']['mean_clash_rate']}")
    print(f"generalization: heldout_rmsd={generalization['mean_heldout_rmsd']} "
          f"train_rmsd={generalization['mean_train_reconstruction_rmsd']}")
    print(f"perf: {perf['train_sec_per_epoch']}s/epoch, "
          f"{perf['sample_sec_per_candidate']}s/sample, {perf['eval_sec_per_candidate']}s/eval")
    print(f"uncertainty: mean docking std across pockets = "
          f"{uncertainty['mean_docking_std_across_pockets']}")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
