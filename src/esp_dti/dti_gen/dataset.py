"""M12-B: build, cache, split and load a data-scale bond-generation dataset.

Turns a manifest of ``PDBID:COMP`` pairs (from ``scripts/fetch_complexes.py``)
plus the downloaded PDB + CCD-ideal-SDF files into a cached list of
:class:`~esp_dti.dti_gen.represent.GenExample` objects carrying a bond matrix,
built through the same element-order and distance guards as the 6-complex M11
set. Provides a Bemis–Murcko **scaffold split** with a leakage audit so no
ligand scaffold, exact ligand SMILES, or PDB id crosses the train/test boundary
— the generation analogue of the M4 structural splits.

The cache is a pickle of our own freshly-built objects (not downloaded data).
PDB/SDF inputs are untrusted and only read, never executed.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def load_manifest(path) -> list[tuple[str, str]]:
    """Parse ``PDBID:COMP`` lines into (pdb_id, comp_id) pairs (upper-cased)."""
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if ":" in line and not line.startswith("#"):
            p, c = line.split(":", 1)
            out.append((p.strip().upper(), c.strip().upper()))
    return out


def build_dataset(raw_dir, manifest, cache_path=None, *, verbose=False):
    """Build GenExamples for every manifest entry that passes the bond guards.

    ``raw_dir`` holds ``pdb/<PDB>.pdb`` and ``sdf/<COMP>_ideal.sdf`` as written by
    the fetcher. Returns (examples, report) where report records per-entry status.
    If ``cache_path`` is given, the examples are pickled there.
    """
    from rdkit import Chem

    from esp_dti.dti_gen.represent import build_gen_example_bonds
    from esp_dti.structural.parse import parse_pdb_file

    raw = Path(raw_dir)
    pairs = load_manifest(manifest)
    examples, report = [], []
    for pid, comp in pairs:
        pdb_path = raw / "pdb" / f"{pid}.pdb"
        sdf_path = raw / "sdf" / f"{comp}_ideal.sdf"
        if not pdb_path.exists() or not sdf_path.exists():
            report.append({"pdb_id": pid, "comp": comp, "status": "missing_files"})
            continue
        tmpl = Chem.MolFromMolFile(str(sdf_path), sanitize=True, removeHs=True)
        if tmpl is None:
            report.append({"pdb_id": pid, "comp": comp, "status": "template_unreadable"})
            continue
        try:
            ex = build_gen_example_bonds(parse_pdb_file(str(pdb_path), pdb_id=pid),
                                         template_mol=tmpl, resname=comp)
        except Exception as e:  # noqa: BLE001 - one bad entry must not kill the build
            report.append({"pdb_id": pid, "comp": comp, "status": f"error:{type(e).__name__}"})
            continue
        if ex is None:
            report.append({"pdb_id": pid, "comp": comp, "status": "guard_rejected"})
            continue
        examples.append(ex)
        report.append({"pdb_id": pid, "comp": comp, "status": "ok",
                       "n_ligand": int(ex.n_ligand), "n_pocket": int(ex.n_pocket)})
        if verbose:
            print(f"  {pid}:{comp}  n_lig={ex.n_ligand} n_pocket={ex.n_pocket}")
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(examples, f)
    return examples, report


def load_dataset(cache_path) -> list:
    """Load the pickled example list written by :func:`build_dataset`."""
    with open(cache_path, "rb") as f:
        return pickle.load(f)


def murcko_scaffold(smiles: str | None) -> str | None:
    """Bemis–Murcko scaffold SMILES for a ligand, or None if unavailable."""
    if not smiles:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
        scaf = MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles(smiles))
        s = Chem.MolToSmiles(scaf)
        return s or None
    except Exception:  # noqa: BLE001
        return None


@dataclass
class GenSplit:
    train: list
    val: list
    test: list
    meta: dict = field(default_factory=dict)

    def as_dict(self):
        return {"train": self.train, "val": self.val, "test": self.test, "meta": self.meta}


_SINGLETON = "__singleton_"


def _scaffold_labels(examples) -> list:
    """Cluster label (string) per example. A molecule with a Bemis–Murcko scaffold
    is labelled by it, so molecules sharing a scaffold cluster together. An acyclic
    molecule has no scaffold, so it is labelled by its canonical ligand SMILES —
    which keeps identical acyclic ligands in one cluster (never split across the
    train/test boundary); only a molecule with neither becomes its own singleton."""
    labels = []
    for i, e in enumerate(examples):
        s = murcko_scaffold(getattr(e, "smiles", None))
        if not s:
            s = getattr(e, "smiles", None)      # fall back to exact ligand identity
        labels.append(s if s else f"{_SINGLETON}{i}")
    return labels


def scaffold_split(examples, *, val_frac=0.1, test_frac=0.2, seed=42) -> GenSplit:
    """Hold-out-cluster split so no Bemis–Murcko scaffold spans train/val/test."""
    from esp_dti.structural.splits import _group_split
    labels = _scaffold_labels(examples)
    train, val, test = _group_split(labels, val_frac=val_frac, test_frac=test_frac, seed=seed)
    return GenSplit(train=train, val=val, test=test, meta={
        "type": "scaffold_cold", "n": len(examples),
        "n_scaffolds": len({x for x in labels if isinstance(x, str)}),
        "val_frac": val_frac, "test_frac": test_frac, "seed": seed})


def audit_split(examples, split: GenSplit) -> dict:
    """Confirm no scaffold, exact ligand SMILES, or PDB id crosses train/test."""
    findings = []

    def overlap(name, labels):
        tr = {labels[i] for i in split.train}
        te = {labels[i] for i in split.test}
        shared = {x for x in (tr & te)
                  if x not in (None, "") and not (isinstance(x, str) and x.startswith(_SINGLETON))}
        findings.append({"check": name, "shared": len(shared),
                         "severity": "CRITICAL" if shared else "OK"})

    overlap("scaffold", _scaffold_labels(examples))
    overlap("ligand_smiles", [getattr(e, "smiles", None) for e in examples])
    overlap("pdb_id", [getattr(e, "pdb_id", None) for e in examples])
    passed = all(f["severity"] != "CRITICAL" for f in findings)
    return {"split_type": split.meta.get("type"), "passed": passed, "findings": findings,
            "n_train": len(split.train), "n_val": len(split.val), "n_test": len(split.test)}


def dataset_stats(examples) -> dict:
    """Summary numbers for a report: sizes, distinct ligands/scaffolds, atom counts."""
    smis = [getattr(e, "smiles", None) for e in examples]
    scaf = {s for s in _scaffold_labels(examples) if isinstance(s, str)}
    nlig = np.array([e.n_ligand for e in examples]) if examples else np.array([0])
    npoc = np.array([e.n_pocket for e in examples]) if examples else np.array([0])
    return {"n_examples": len(examples),
            "n_distinct_ligands": len({s for s in smis if s}),
            "n_scaffolds": len(scaf),
            "ligand_atoms_mean": round(float(nlig.mean()), 1),
            "ligand_atoms_min": int(nlig.min()), "ligand_atoms_max": int(nlig.max()),
            "pocket_atoms_mean": round(float(npoc.mean()), 1)}
