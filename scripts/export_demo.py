"""Export a self-contained JSON for the online ESP-DTI generation demo (M11-D).

The demo shows what the bond-aware pipeline *honestly* does at n=6 complexes:

  * For each real target: the native co-crystal ligand, and the pipeline's
    **round-trip** of it — represent the ligand as atoms + 3D coordinates + a
    bond matrix, then decode back through RDKit *sanitization* to a real molecule
    with bond orders. This is the genuine achievement (lossless on all 6,
    including the carbazole case that breaks aromatic-flag decoders), and it is
    what the depicted molecules are: recovered, not de-novo-designed.
  * A single honest **de-novo summary**: unconditional samples sanitize but
    fragment into disconnected pieces at this data scale (connected rate, mean
    largest-fragment fraction), with the connectivity-vs-change finding (report
    §4). No fragmented point-cloud is dressed up as a "generated molecule".

The output drives a static web artifact — no server, no live model — so it is
shareable while faithful.

    python -I scripts/export_demo.py --pdb-dir <dir> \
        --ligands 1STP:BTN,3PBL:ETQ,4DKL:BF0,1IEP:STI,2RH1:CAU,3ERT:OHT \
        --template-dir <dir>/ideal --out docs/demo/demo-data.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from esp_dti.dti_gen.bonds import decode_with_bonds
from esp_dti.dti_gen.generate import GenConfig, Generator
from esp_dti.dti_gen.represent import build_gen_example_bonds
from esp_dti.structural.parse import parse_pdb_file

TARGET_NAMES = {
    "1STP": "Streptavidin", "3PBL": "Dopamine D3 receptor",
    "4DKL": "μ-opioid receptor", "1IEP": "Abl kinase (imatinib)",
    "2RH1": "β2-adrenergic receptor", "3ERT": "Estrogen receptor α",
}


def svg_for(mol, size=260):
    """Clean 2D SVG for a molecule (2D coords computed fresh)."""
    m = Chem.Mol(mol)
    try:
        m = Chem.RemoveHs(m)
    except Exception:  # noqa: BLE001 - best-effort H strip for a cleaner 2D depiction
        m = Chem.Mol(mol)
    rw = Chem.Mol(m)
    rw.RemoveAllConformers()
    from rdkit.Chem import AllChem
    AllChem.Compute2DCoords(rw)
    d = rdMolDraw2D.MolDraw2DSVG(size, size)
    d.drawOptions().clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(d, rw)
    d.FinishDrawing()
    return d.GetDrawingText()


def load_examples(pdb_dir, ligands, template_dir):
    lig_map = {}
    for tok in ligands.split(","):
        if ":" in tok:
            pid, res = tok.split(":", 1)
            lig_map[pid.upper()] = res.upper()
    out = []
    for f in sorted(Path(pdb_dir).glob("*.pdb")):
        pid = f.stem.upper()
        res = lig_map.get(pid)
        if not res:
            continue
        tpath = Path(template_dir) / f"{res}_ideal.sdf"
        if not tpath.exists():
            continue
        tmpl = Chem.MolFromMolFile(str(tpath), sanitize=True, removeHs=True)
        ex = build_gen_example_bonds(parse_pdb_file(str(f), pdb_id=pid),
                                     template_mol=tmpl, resname=res)
        if ex is not None:
            out.append((ex, res))
    return out


def native_entry(ex, res):
    mol = Chem.MolFromSmiles(ex.smiles) if ex.smiles else None
    return {"pdb_id": ex.pdb_id, "name": TARGET_NAMES.get(ex.pdb_id, ex.pdb_id),
            "ligand_code": res, "n_pocket_atoms": int(ex.n_pocket),
            "n_ligand_atoms": int(ex.n_ligand), "smiles": ex.smiles,
            "svg": svg_for(mol) if mol is not None else None}


def _valid(mol, flags):
    return mol is not None and not any("sanitize_failed" in f or "no_valid_atoms" in f
                                       for f in flags)


def roundtrip_entry(ex):
    """Decode the ground-truth (types, coords, bond matrix) and confirm it
    sanitizes back to the real molecule — the pipeline's honest, lossless output."""
    mol, flags = decode_with_bonds(ex.ligand_types, ex.ligand_coords, ex.bond_types)
    ok = _valid(mol, flags)
    smi = Chem.MolToSmiles(mol) if ok else None
    ref = (Chem.MolToSmiles(Chem.MolFromSmiles(ex.smiles), isomericSmiles=False)
           if ex.smiles else None)
    got = (Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=False) if smi else None)
    up = np.triu(ex.bond_types, 1)
    return {"sanitizes": ok, "constitution_matches": bool(got and ref and got == ref),
            "smiles": smi, "svg": svg_for(mol) if ok else None,
            "n_single": int((up == 1).sum()), "n_double": int((up == 2).sum()),
            "n_triple": int((up == 3).sum()), "n_aromatic": int((up == 4).sum())}


def de_novo_summary(gen, examples, k, seed):
    """Unconditional samples across all targets: do they form connected molecules?
    Reported honestly (sanitize rate, connected rate, mean largest-fragment
    fraction) with one representative fragmented SMILES — NOT rendered as molecules."""
    valid = connected = 0
    fracs, example_frag = [], None
    n = 0
    for ex in examples:
        for s in range(k):
            coords, types, bmat = gen.sample_bonds(ex, use_size_prior=True, seed=seed + s)
            mol, flags = decode_with_bonds(types, coords, bmat)
            n += 1
            if _valid(mol, flags):
                valid += 1
                frag = mol.GetNumAtoms() / max(1, len(types))
                fracs.append(frag)
                is_conn = not any(f.startswith("fragments:") for f in flags)
                if is_conn:
                    connected += 1
                elif example_frag is None:
                    # show the TRUE multi-fragment molecule (dotted SMILES), not the
                    # largest-fragment extraction, so the fragmentation is visible
                    raw, raw_flags = decode_with_bonds(types, coords, bmat,
                                                       largest_fragment=False)
                    if raw is not None and not any(
                            "sanitize_failed" in f for f in raw_flags):
                        example_frag = Chem.MolToSmiles(raw)
    return {"n": n, "valid": valid, "connected": connected,
            "mean_largest_frag_frac": round(float(np.mean(fracs)), 3) if fracs else 0.0,
            "example_fragmented_smiles": example_frag}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb-dir", required=True)
    ap.add_argument("--ligands", required=True)
    ap.add_argument("--template-dir", required=True)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--timesteps", type=int, default=200)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda|cuda:N|mps")
    ap.add_argument("--out", default="docs/demo/demo-data.json")
    args = ap.parse_args()

    pairs = load_examples(args.pdb_dir, args.ligands, args.template_dir)
    examples = [ex for ex, _ in pairs]
    print(f"{len(examples)} bond-annotated targets")

    cfg = GenConfig(method="bonds", epochs=args.epochs, timesteps=args.timesteps,
                    seed=args.seed, device=args.device)
    print(f"training bond generator (epochs={args.epochs})...")
    gen = Generator(cfg)
    gen.train(examples)

    targets = []
    for ex, res in pairs:
        print(f"  round-trip {ex.pdb_id} ({TARGET_NAMES.get(ex.pdb_id, '')})...")
        targets.append({"native": native_entry(ex, res), "roundtrip": roundtrip_entry(ex)})

    print("de-novo connectivity summary...")
    denovo = de_novo_summary(gen, examples, args.k, args.seed)
    print(f"  de novo: valid={denovo['valid']}/{denovo['n']} "
          f"connected={denovo['connected']}/{denovo['n']} "
          f"mean_largest_frag_frac={denovo['mean_largest_frag_frac']}")

    rt_ok = sum(1 for t in targets if t["roundtrip"]["sanitizes"])
    rt_match = sum(1 for t in targets if t["roundtrip"]["constitution_matches"])
    data = {
        "title": "ESP-DTI · bond-aware molecular representation & generation",
        "n_targets": len(targets),
        "k_per_target": args.k,
        "method": "joint E(3)-equivariant diffusion over atoms + coordinates + bonds",
        "roundtrip_sanitize": f"{rt_ok}/{len(targets)}",
        "roundtrip_match": f"{rt_match}/{len(targets)}",
        "de_novo": denovo,
        "regime": (f"Trained on {len(examples)} real crystal complexes. The depicted "
                   "molecules are the pipeline's lossless round-trip of the native "
                   "ligands (represent as atoms+coords+bonds, then decode through RDKit "
                   "sanitization) — recovered, not de-novo-designed. De-novo generation "
                   "at this data scale sanitizes but fragments into disconnected pieces "
                   "(see de_novo); it is reported, not depicted as molecules. Nothing "
                   "here is a validated drug or a binding claim."),
        "targets": targets,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, default=str))
    kb = out.stat().st_size / 1024
    print(f"\nsaved {out} ({kb:.0f} KB); round-trip sanitize {rt_ok}/{len(targets)}, "
          f"constitution-match {rt_match}/{len(targets)}")


if __name__ == "__main__":
    main()
