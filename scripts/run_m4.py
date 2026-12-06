"""M4 driver: ingest real protein-ligand complexes -> pockets -> quality filter
-> leakage-controlled split -> frozen manifest.

Reads PDB files (untrusted downloads) as data only. Run with -I and pass the
directory as an argument:

    python -I scripts/run_m4.py --pdb-dir <dir> \
        --ligands 1IEP:STI,3PBL:ETQ,4DKL:4VO,2RH1:CAU,1STP:BTN,3ERT:OHT \
        --out-dir docs/experiments/m4-runs/rcsb-demo

With no --ligands hint for an entry, the largest HETATM residue is chosen (a
heuristic that can select a crystallization additive; prefer curated ligand
codes, as PDBbind/CrossDocked do).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from esp_dti.structural.complex import ingest_complex
from esp_dti.structural.manifest import StructuralManifest
from esp_dti.structural.parse import ligand_from_sdf, parse_pdb_file
from esp_dti.structural.quality import QualityConfig
from esp_dti.structural.splits import audit_structural_split, structural_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb-dir", required=True)
    ap.add_argument("--ligands", default="", help="comma list pdbid:RESNAME")
    ap.add_argument("--ligand-sdf-dir", default="",
                    help="dir of <RESNAME>.sdf for reliable bond orders/SMILES")
    ap.add_argument("--cutoff", type=float, default=8.0)
    ap.add_argument("--split-by", choices=["protein", "ligand", "pocket"], default="protein")
    ap.add_argument("--out-dir", default="docs/experiments/m4-runs/rcsb-demo")
    args = ap.parse_args()

    lig_map = {}
    for tok in args.ligands.split(","):
        if ":" in tok:
            pid, res = tok.split(":", 1)
            lig_map[pid.upper()] = res.upper()

    cfg = QualityConfig()
    examples = []
    pdb_files = sorted(Path(args.pdb_dir).glob("*.pdb"))
    for f in pdb_files:
        pid = f.stem.upper()
        parsed = parse_pdb_file(str(f), pdb_id=pid)
        resname = lig_map.get(pid)
        sdf_mol = None
        if args.ligand_sdf_dir and resname:
            sdf_path = Path(args.ligand_sdf_dir) / f"{resname}.sdf"
            if sdf_path.exists():
                sdf_mol = ligand_from_sdf(str(sdf_path))
        ex = ingest_complex(parsed, cutoff=args.cutoff,
                            ligand_resname=resname, sdf_mol=sdf_mol, cfg=cfg)
        examples.append(ex)
        status = "PASS" if ex.passed else "FAIL"
        extra = ""
        if any("covalent" in fl for fl in ex.quality["flags"]):
            extra += " [covalent?]"
        if not ex.passed:
            extra += " " + ";".join(ex.quality["reasons"])
        print(f"{pid}: {status} lig={ex.ligand_resname or '-':<4} "
              f"heavy={ex.ligand_heavy_atoms:>2} pocket_res={ex.n_pocket_residues:>2} "
              f"res={ex.resolution} smiles={'yes' if ex.ligand_smiles else 'no'}{extra}")

    passed = [e for e in examples if e.passed]
    print(f"\n{len(passed)}/{len(examples)} passed quality filters")

    split = structural_split(passed, by=args.split_by, test_frac=0.34, val_frac=0.0, seed=42) \
        if len(passed) >= 3 else None
    audit = audit_structural_split(passed, split) if split else {}
    if split:
        print(f"split({args.split_by}): train={len(split.train)} test={len(split.test)} "
              f"audit_passed={audit['passed']}")

    manifest = StructuralManifest(
        dataset="rcsb-demo",
        examples=[e.to_record() for e in examples],
        split=split.as_dict() if split else {},
        split_audit=audit,
        config={"cutoff": args.cutoff, "split_by": args.split_by,
                "quality": cfg.__dict__, "ligand_map": lig_map,
                "source": "RCSB files.rcsb.org"},
    )
    out = Path(args.out_dir) / "manifest.json"
    manifest.save(out)
    print(f"\nmanifest: {out}")
    print(json.dumps(manifest.summary(), indent=2))


if __name__ == "__main__":
    main()
