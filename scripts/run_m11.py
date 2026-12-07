"""M11 driver: bond-aware generation on real crystal complexes.

M5/M6 generated atoms + coordinates and *guessed* connectivity, so the decoded
molecule was at best a single-bond skeleton (bond orders never recovered). M11
makes the bond matrix a jointly-diffused variable, so a sample decodes — via
RDKit sanitization — into a real molecule with double / triple / aromatic bonds.

Experiments (all CPU; reads PDB + CCD-ideal SDF as untrusted data, run with -I):

  0. Native round-trip — decode the ground-truth (types, coords, bond-matrix) of
     each complex and confirm it sanitizes back to the real molecule. This checks
     the representation + bond decoder are lossless before any model is involved.
  1. Real-validity of sampled molecules — fraction of samples that RDKit
     *sanitizes* (true chemical validity, not M6's connectivity-only check), plus
     the bond-order content (how many samples carry a double/triple/aromatic bond)
     and QED/SA of the valid ones.
  2. Bond-order baseline — the same sampled atoms + coords decoded by the M6
     geometry-only valence decoder (single bonds only). The validity/credit gap
     is what the generated bond matrix buys.
  3. Native-bond recovery — reconstruct each ligand's bonds (sample conditioned on
     its own pocket) and compare the generated bond matrix to the true one.

At 3-6 complexes this is the memorization regime (documented): the honest signal
is round-trip losslessness + that sampled molecules sanitize *with* real bond
orders, not a generalization claim.

    python -I scripts/run_m11.py --pdb-dir <dir> \
        --ligands 1STP:BTN,3PBL:ETQ,4DKL:BF0,1IEP:STI,2RH1:CAU,3ERT:OHT \
        --template-dir <dir>/ideal --out docs/experiments/m11-runs/rcsb-demo.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from rdkit import Chem

from esp_dti.dti_eval import chem as chem_mod
from esp_dti.dti_eval import sa as sa_mod
from esp_dti.dti_gen.bonds import decode_with_bonds
from esp_dti.dti_gen.generate import GenConfig, Generator
from esp_dti.dti_gen.represent import build_gen_example_bonds, decode_to_mol_valence
from esp_dti.structural.parse import parse_pdb_file


def load_examples(pdb_dir, ligands, template_dir):
    lig_map = {}
    for tok in ligands.split(","):
        if ":" in tok:
            pid, res = tok.split(":", 1)
            lig_map[pid.upper()] = res.upper()
    examples = []
    for f in sorted(Path(pdb_dir).glob("*.pdb")):
        pid = f.stem.upper()
        res = lig_map.get(pid)
        if res is None:
            continue
        tpath = Path(template_dir) / f"{res}_ideal.sdf"
        if not tpath.exists():
            print(f"  {pid}: no template {tpath.name}, skipped")
            continue
        tmpl = Chem.MolFromMolFile(str(tpath), sanitize=True, removeHs=True)
        ex = build_gen_example_bonds(parse_pdb_file(str(f), pdb_id=pid),
                                     template_mol=tmpl, resname=res)
        if ex is None:
            print(f"  {pid}: bond example could not be built, skipped")
            continue
        examples.append(ex)
        print(f"  {pid}: n_lig={ex.n_ligand} n_pocket={ex.n_pocket} smiles={ex.smiles}")
    return examples


def _valid(mol, flags):
    return mol is not None and not any("sanitize_failed" in f or "no_valid_atoms" in f
                                       for f in flags)


def _bond_order_content(bmat):
    up = np.triu(bmat, 1)
    return {"n_bonds": int((up > 0).sum()), "n_single": int((up == 1).sum()),
            "n_double": int((up == 2).sum()), "n_triple": int((up == 3).sum()),
            "n_aromatic": int((up == 4).sum())}


def experiment_roundtrip(examples):
    """Decode ground-truth (types, coords, bonds); must sanitize to the real mol."""
    rows = []
    for ex in examples:
        mol, flags = decode_with_bonds(ex.ligand_types, ex.ligand_coords, ex.bond_types)
        ok = _valid(mol, flags)
        smi = Chem.MolToSmiles(mol) if ok else None
        # Constitutional match (stereo-insensitive): the bond representation + decoder
        # recover the 2D molecular graph and bond orders, NOT chirality (the model is
        # reflection-invariant by construction; see M6). Comparing isomeric SMILES
        # would penalize that documented limitation, so compare constitution.
        ref = (Chem.MolToSmiles(Chem.MolFromSmiles(ex.smiles), isomericSmiles=False)
               if ex.smiles else None)
        got = (Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=False)
               if smi else None)
        match = got is not None and ref is not None and got == ref
        rows.append({"pdb_id": ex.pdb_id, "sanitizes": ok,
                     "constitution_matches_ref": bool(match),
                     "smiles": smi, **_bond_order_content(ex.bond_types)})
    return rows


def experiment_sampled_validity(gen, examples, k, seed):
    bond_rows, m6_rows = [], []
    for ex in examples:
        for s in range(k):
            coords, types, bmat = gen.sample_bonds(ex, use_size_prior=True, seed=seed + s)
            mol, flags = decode_with_bonds(types, coords, bmat)
            ok = _valid(mol, flags)
            connected = ok and not any(f.startswith("fragments:") for f in flags)
            # fraction of atoms kept in the largest fragment (1.0 = fully connected)
            frag_frac = (mol.GetNumAtoms() / max(1, len(types))) if ok else 0.0
            boc = _bond_order_content(bmat)
            qed = None
            if ok:
                rep = chem_mod.analyze(mol)
                qed = rep.qed if rep.valid else None
            sa = sa_mod.synthetic_accessibility(mol) if ok else None
            bond_rows.append({"valid": ok, "connected": connected,
                              "largest_frag_frac": round(frag_frac, 4),
                              "qed": qed, "sa": sa,
                              "has_multibond": boc["n_double"] + boc["n_triple"]
                              + boc["n_aromatic"] > 0, **boc})
            # same atoms+coords, but geometry-only single-bond decoder (M6)
            m6_mol, m6_flags = decode_to_mol_valence(types, coords)
            m6_ok = m6_mol is not None and not any("failed" in f for f in m6_flags)
            m6_rows.append({"valid": m6_ok})
    return bond_rows, m6_rows


def experiment_bond_recovery(examples, cfg, seed):
    """Per-pocket: train, sample conditioned on its own pocket, compare bond
    matrix to the native one (how often the generated bond order per true bond
    equals the real order)."""
    rows = []
    for ex in examples:
        g = Generator(cfg)
        g.train([ex])  # memorize this one (recovery, not generalization)
        _, _, bmat = g.sample_bonds(ex, n_atoms=ex.n_ligand, seed=seed)
        true = ex.bond_types
        n = min(bmat.shape[0], true.shape[0])
        up = np.triu_indices(n, 1)
        tb = true[:n, :n][up]
        gb = bmat[:n, :n][up]
        mask_true = tb > 0
        edge_acc = float((gb == tb).mean()) if len(tb) else 0.0
        order_acc = float((gb[mask_true] == tb[mask_true]).mean()) if mask_true.any() else 0.0
        rows.append({"pdb_id": ex.pdb_id, "edge_accuracy": round(edge_acc, 4),
                     "bond_order_accuracy_on_true_bonds": round(order_acc, 4)})
    return rows


def experiment_reconstruction_curve(gen, examples, levels, seeds):
    """Partial-noise reconstruction: seed from each real ligand (coords+types+
    bond matrix), noise to start_t, denoise. Is there a start_t that yields a
    CONNECTED molecule that is also materially DIFFERENT from the seed? Reports
    connectivity, atom-type change and RMSD vs. the original per noise level."""
    rows = []
    for st in levels:
        connected = valid = 0
        tchg, rmsds, n = [], [], 0
        for ex in examples:
            for s in seeds:
                c, t, bm = gen.reconstruct_bonds(ex, start_t=st, seed=s)
                mol, flags = decode_with_bonds(t, c, bm)
                n += 1
                if _valid(mol, flags):
                    valid += 1
                    if not any(f.startswith("fragments:") for f in flags):
                        connected += 1
                tchg.append(float((t != ex.ligand_types).mean()))
                rmsds.append(float(np.sqrt(((c - ex.ligand_coords) ** 2).sum(1).mean())))
        rows.append({"start_t": st, "n": n, "valid": valid, "connected": connected,
                     "type_change": round(float(np.mean(tchg)), 4),
                     "rmsd": round(float(np.mean(rmsds)), 4)})
    return rows


def _agg_validity(rows):
    v = [r["valid"] for r in rows]
    conn = [r.get("connected", False) for r in rows]
    mb = [r for r in rows if r.get("has_multibond")]
    def m(key, src=rows):
        vals = [r[key] for r in src if r.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None
    return {"n": len(rows), "valid_rate": round(float(np.mean(v)), 4) if v else 0.0,
            "connected_rate": round(float(np.mean(conn)), 4) if conn else 0.0,
            "mean_largest_frag_frac": m("largest_frag_frac"),
            "multibond_rate": round(len(mb) / len(rows), 4) if rows else 0.0,
            "mean_qed_valid": m("qed"), "mean_sa_valid": m("sa")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb-dir", required=True)
    ap.add_argument("--ligands", required=True)
    ap.add_argument("--template-dir", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--timesteps", type=int, default=200)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda|cuda:N|mps")
    ap.add_argument("--out", default="docs/experiments/m11-runs/rcsb-demo.json")
    args = ap.parse_args()

    print("loading bond-annotated examples...")
    examples = load_examples(args.pdb_dir, args.ligands, args.template_dir)
    print(f"{len(examples)} bond-annotated examples")
    if not examples:
        raise SystemExit("no examples")

    print("experiment 0: native round-trip (lossless representation check)...")
    roundtrip = experiment_roundtrip(examples)
    for r in roundtrip:
        print(f"  {r['pdb_id']}: sanitizes={r['sanitizes']} "
              f"constitution_match={r['constitution_matches_ref']} "
              f"(S{r['n_single']}/D{r['n_double']}/T{r['n_triple']}/A{r['n_aromatic']})")

    cfg = GenConfig(method="bonds", epochs=args.epochs, timesteps=args.timesteps,
                    seed=args.seed, device=args.device)
    print(f"training bond generator (epochs={args.epochs}, timesteps={args.timesteps})...")
    t0 = time.perf_counter()
    gen = Generator(cfg)
    gen.train(examples)
    train_s = time.perf_counter() - t0

    print("experiment 1+2: sampled real-validity vs. geometry-only decoder...")
    bond_rows, m6_rows = experiment_sampled_validity(gen, examples, args.k, args.seed)
    bond_agg = _agg_validity(bond_rows)
    m6_valid = round(float(np.mean([r["valid"] for r in m6_rows])), 4)

    print("experiment 4: reconstruction connectivity-vs-change curve...")
    recon_curve = experiment_reconstruction_curve(
        gen, examples, levels=[10, 14, 18, 25, args.timesteps],
        seeds=list(range(200, 204)))
    for r in recon_curve:
        print(f"  start_t={r['start_t']}: connected={r['connected']}/{r['n']} "
              f"type_change={r['type_change']} rmsd={r['rmsd']}A")

    print("experiment 3: native-bond recovery (per-pocket memorize+reconstruct)...")
    rec_cfg = GenConfig(method="bonds", epochs=max(200, args.epochs),
                        timesteps=args.timesteps, seed=args.seed, device=args.device)
    recovery = experiment_bond_recovery(examples, rec_cfg, args.seed)
    for r in recovery:
        print(f"  {r['pdb_id']}: edge_acc={r['edge_accuracy']} "
              f"order_acc_on_true={r['bond_order_accuracy_on_true_bonds']}")

    result = {
        "n_examples": len(examples), "method": "bonds",
        "train_sec_per_epoch": round(train_s / cfg.epochs, 4),
        "roundtrip": roundtrip,
        "roundtrip_sanitize_rate": round(
            float(np.mean([r["sanitizes"] for r in roundtrip])), 4),
        "roundtrip_match_rate": round(
            float(np.mean([r["constitution_matches_ref"] for r in roundtrip])), 4),
        "sampled_bond_aware": bond_agg,
        "sampled_geometry_only_valid_rate": m6_valid,
        "reconstruction_curve": recon_curve,
        "bond_recovery": recovery,
        "mean_edge_accuracy": round(
            float(np.mean([r["edge_accuracy"] for r in recovery])), 4),
        "mean_bond_order_accuracy_on_true_bonds": round(
            float(np.mean([r["bond_order_accuracy_on_true_bonds"] for r in recovery])), 4),
        "regime_note": (f"{len(examples)} complexes: memorization regime. Signal is "
                        "round-trip losslessness + sampled molecules sanitizing WITH "
                        "real bond orders, not generalization."),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str))

    print("\n=== M11 EVIDENCE SUMMARY ===")
    print(f"native round-trip: sanitize={result['roundtrip_sanitize_rate']} "
          f"constitution-match={result['roundtrip_match_rate']}")
    print(f"sampled bond-aware: valid_rate={bond_agg['valid_rate']} "
          f"connected_rate={bond_agg['connected_rate']} "
          f"largest_frag_frac={bond_agg['mean_largest_frag_frac']} "
          f"multibond_rate={bond_agg['multibond_rate']} "
          f"qed={bond_agg['mean_qed_valid']} sa={bond_agg['mean_sa_valid']}")
    print(f"sampled geometry-only (M6) valid_rate={m6_valid}")
    best = max(recon_curve, key=lambda r: r["connected"])
    print(f"reconstruction: best connectivity {best['connected']}/{best['n']} at "
          f"start_t={best['start_t']} (type_change={best['type_change']}) — "
          "connectivity only survives near-copy noise levels")
    print(f"native-bond recovery: edge_acc={result['mean_edge_accuracy']} "
          f"order_acc_on_true={result['mean_bond_order_accuracy_on_true_bonds']}")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
