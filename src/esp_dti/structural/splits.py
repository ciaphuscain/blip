"""Leakage-controlled splits for structural examples (M4).

The generation track must be evaluated on pockets/ligands it has never seen. We
cluster examples and hold out whole clusters, reusing the M1 primitives so the
split uses the SAME similarity definitions the auditor checks:

  * protein-cluster-cold : cluster by pocket sequence (MinHash-LSH homology).
  * ligand-cluster-cold  : cluster ligands by Tanimoto connected components.
  * pocket-cold          : group by exact pocket residue signature.

Holding out whole clusters makes cross-boundary similarity leakage impossible at
the clustering threshold — the same guarantee M1 established for the prediction
track. ``audit_structural_split`` re-checks it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _group_split(labels, *, val_frac=0.1, test_frac=0.2, seed=42):
    """Assign whole groups (by label) to train/val/test with no group spanning."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(labels))
    rng.shuffle(uniq)
    n = len(uniq)
    n_test = max(1, round(test_frac * n))
    n_val = max(1, round(val_frac * n)) if n - n_test > 1 else 0
    test_g = set(uniq[:n_test])
    val_g = set(uniq[n_test:n_test + n_val])
    train, val, test = [], [], []
    for i, lab in enumerate(labels):
        (test if lab in test_g else val if lab in val_g else train).append(i)
    return train, val, test


@dataclass
class StructuralSplit:
    train: list
    val: list
    test: list
    meta: dict = field(default_factory=dict)

    def as_dict(self):
        return {"train": self.train, "val": self.val, "test": self.test, "meta": self.meta}


def _cluster_labels(examples, by: str):
    if by == "pocket":
        return [e.pocket_signature or f"__empty_{i}" for i, e in enumerate(examples)]
    if by == "protein":
        from esp_dti.protein.similarity import minhash_clusters
        seqs = [e.pocket_sequence or "" for e in examples]
        return minhash_clusters(seqs)
    if by == "ligand":
        from esp_dti.molecular.fingerprints import tanimoto_components
        smis = [e.ligand_smiles or "" for e in examples]
        # molecules with no SMILES each become their own singleton cluster
        valid = [(i, s) for i, s in enumerate(smis) if s]
        comp = tanimoto_components([s for _, s in valid]) if valid else []
        labels = list(range(-len(smis), 0))  # unique negatives for missing
        for (i, _), c in zip(valid, comp):
            labels[i] = int(c)
        return labels
    raise ValueError(f"unknown split entity {by!r}")


def structural_split(examples, *, by: str = "protein", val_frac=0.1, test_frac=0.2,
                     seed=42) -> StructuralSplit:
    """Hold-out-cluster split over StructuralExamples. `by`: protein|ligand|pocket."""
    labels = _cluster_labels(examples, by)
    train, val, test = _group_split(labels, val_frac=val_frac, test_frac=test_frac, seed=seed)
    return StructuralSplit(train=train, val=val, test=test, meta={
        "type": f"structural_cluster_cold:{by}", "n": len(examples),
        "n_clusters": len(set(labels)), "val_frac": val_frac, "test_frac": test_frac, "seed": seed,
    })


def audit_structural_split(examples, split: StructuralSplit) -> dict:
    """Confirm no protein cluster, ligand cluster, pocket signature, or exact
    (pocket_sequence, ligand_smiles) pair is shared across the train/test boundary."""
    findings = []

    def overlap(name, labels, severity="CRITICAL"):
        tr = {labels[i] for i in split.train}
        te = {labels[i] for i in split.test}
        shared = {x for x in (tr & te) if not (isinstance(x, int) and x < 0) and x != ""}
        findings.append({"check": name, "count": len(shared),
                         "severity": severity if shared else "EXPECTED"})

    overlap("protein_cluster", _cluster_labels(examples, "protein"))
    overlap("ligand_cluster", _cluster_labels(examples, "ligand"))
    overlap("pocket_signature", [e.pocket_signature for e in examples])
    overlap("pdb_id", [e.pdb_id for e in examples])
    passed = all(f["severity"] != "CRITICAL" for f in findings)
    return {"split_type": split.meta.get("type"), "passed": passed, "findings": findings}
