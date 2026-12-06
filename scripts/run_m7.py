"""M7 driver: ESP-DTI-Eval — independent evaluation + validated docking + ranking.

Pipeline:
  1. Build the reference complexes (ligand pose + pocket) from PDB/SDF.
  2. VALIDATE the docking pose-score proxy by native-pose recognition (native vs.
     randomly displaced decoys). Ranking uses docking only if this passes.
  3. Evaluate + rank a candidate set: the native co-crystal ligands (with poses,
     so docking applies) plus a few pose-free reference molecules and edge cases
     (a PAINS hit, a trivial molecule, an invalid SMILES) — nothing hidden.

Reads PDB/SDF (untrusted) as data only; run with -I.

    python -I scripts/run_m7.py --pdb-dir <dir> \
        --ligands 1IEP:STI,3PBL:ETQ,4DKL:BF0,2RH1:CAU,1STP:BTN,3ERT:OHT \
        --ligand-sdf-dir <dir>/ligsdf \
        --out docs/experiments/m7-runs/rcsb-demo.json

Honesty: no docking *engine* is installed, so "docking" is a geometric
pose-score proxy that must pass the validation gate before it ranks anything;
affinity is never claimed. Here the proxy is validated on the same complexes
whose native ligands are later ranked — fine for a demonstration, but a real
pipeline validates on held-out complexes. The evaluator is independent of
ESP-DTI-Gen (no shared parameters).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rdkit import Chem

from esp_dti.dti_eval.docking import PocketSpec, build_validated_proxy
from esp_dti.dti_eval.rank import Candidate
from esp_dti.dti_gen.represent import (
    LIGAND_ELEMENTS,
    POCKET_ELEMENTS,
    build_gen_example,
)
from esp_dti.structural.parse import ligand_from_sdf, parse_pdb_file

# pose-free reference molecules + deliberate edge cases (not drug claims)
REFERENCE = [
    ("ref_caffeine", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"),
    ("ref_benzoquinone_PAINS", "O=C1C=CC(=O)C=C1"),
    ("edge_methane", "C"),
    ("edge_invalid", "not_a_smiles"),
]


def build_complexes(pdb_dir, ligands, sdf_dir):
    lig_map = {}
    for tok in ligands.split(","):
        if ":" in tok:
            pid, res = tok.split(":", 1)
            lig_map[pid.upper()] = res.upper()
    out = []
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
        if ex is None:
            continue
        smiles = Chem.MolToSmiles(sdf_mol) if sdf_mol is not None else None
        out.append({
            "pdb_id": pid,
            "lig_coords": ex.ligand_coords,
            "lig_elements": [LIGAND_ELEMENTS[i] for i in ex.ligand_types],
            "pocket": PocketSpec(ex.pocket_coords,
                                 [POCKET_ELEMENTS[i] for i in ex.pocket_types]),
            "smiles": smiles,
        })
        print(f"{pid}: ligand_atoms={ex.n_ligand} pocket_atoms={ex.n_pocket} "
              f"smiles={'ok' if smiles else 'none'}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb-dir", required=True)
    ap.add_argument("--ligands", default="")
    ap.add_argument("--ligand-sdf-dir", default="")
    ap.add_argument("--n-decoys", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/experiments/m7-runs/rcsb-demo.json")
    args = ap.parse_args()

    complexes = build_complexes(args.pdb_dir, args.ligands, args.ligand_sdf_dir)
    print(f"\n{len(complexes)} complexes")

    # ---- validate the docking proxy (native-pose recognition) ----
    proxy = build_validated_proxy(complexes, n_decoys=args.n_decoys, seed=args.seed)
    v = proxy.validation
    print(f"\ndocking proxy validation: passed={v['passed']} "
          f"mean_frac_decoys_below_native={v['mean_frac_decoys_below_native']} "
          f"native_best_rate={v['native_best_rate']}")

    # ---- build candidate set: native ligands (with poses) + references ----
    # Each native ligand's pose lives in its OWN pocket-centered frame, so docking
    # scores each against its own pocket; pose-free references get no docking term.
    from esp_dti.dti_eval.rank import compose_and_rank, evaluate_one

    evals = []
    for c in complexes:
        cand = Candidate(cid=f"native_{c['pdb_id']}", smiles=c["smiles"],
                         pose_coords=c["lig_coords"], pose_elements=c["lig_elements"])
        evals.append(evaluate_one(cand, pocket=c["pocket"], proxy=proxy))
    for cid, smi in REFERENCE:
        evals.append(evaluate_one(Candidate(cid=cid, smiles=smi), pocket=None, proxy=proxy))

    ranked = compose_and_rank(evals, proxy=proxy)

    print("\n=== RANKING (composite, higher = better; invalid last) ===")
    for e in ranked:
        dk = f"{e.docking_score:.3f}" if e.docking_score is not None else f"– ({e.docking_note})"
        comp = f"{e.composite:.4f}" if e.composite is not None else "n/a"
        print(f"  #{e.rank} {e.cid:24s} comp={comp} qed={e.chem.get('qed')} "
              f"sa={e.sa_score} dock={dk} valid={e.valid} flags={e.flags}")

    result = {
        "n_complexes": len(complexes),
        "docking_validation": v,
        "ranking": [e.to_dict() for e in ranked],
        "weights_note": "composite weights are a documented default heuristic, "
                        "not a learned optimum; all raw sub-scores are reported",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
