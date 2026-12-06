"""Split generators for DTI prediction (M1).

Every split returns a dict ``{"train": [idx...], "val": [...], "test": [...],
"meta": {...}}`` where indices are positional into the standardized DataFrame
(call ``df.reset_index(drop=True)`` first).

Splits provided:
  * random            — warm-start; sanity only, NOT evidence of generalization
  * cold (by=...)     — hold out whole drugs / targets / scaffolds
  * joint_cold        — hold out drugs AND targets; test pairs have both unseen
  * cross_domain      — cluster drugs + proteins, disjoint cluster support
                        (DrugBAN-style); the hardest, most honest protocol

Cold/joint/cross-domain splits are what make a generalization claim defensible
(spec Part IV.8.6). A model good only on the random split has shown nothing.
"""

from __future__ import annotations

import random as _random
from typing import Iterable

import pandas as pd


def _merge_labels_by_key(labels: list, keys: list) -> list:
    """Merge cluster labels so items sharing a non-empty key become one cluster."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    # union within existing label, then across shared keys
    first_of_label: dict = {}
    for i, lab in enumerate(labels):
        find(i)
        if lab in first_of_label:
            union(i, first_of_label[lab])
        else:
            first_of_label[lab] = i
    first_of_key: dict = {}
    for i, k in enumerate(keys):
        if not k:
            continue
        if k in first_of_key:
            union(i, first_of_key[k])
        else:
            first_of_key[k] = i

    relabel, out = {}, []
    for i in range(len(labels)):
        r = find(i)
        if r not in relabel:
            relabel[r] = len(relabel)
        out.append(relabel[r])
    return out


def _assign_groups(groups: list, val_frac: float, test_frac: float, seed: int):
    """Partition unique group keys into train/val/test sets of groups."""
    uniq = sorted(set(groups))
    rng = _random.Random(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    test_g = set(uniq[:n_test])
    val_g = set(uniq[n_test : n_test + n_val])
    train_g = set(uniq[n_test + n_val :])
    return train_g, val_g, test_g


def random_split(df: pd.DataFrame, *, val_frac=0.1, test_frac=0.2, seed=42) -> dict:
    """Row-level random split (warm start). Sanity check only."""
    idx = list(range(len(df)))
    rng = _random.Random(seed)
    rng.shuffle(idx)
    n = len(idx)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    test = sorted(idx[:n_test])
    val = sorted(idx[n_test : n_test + n_val])
    train = sorted(idx[n_test + n_val :])
    return {"train": train, "val": val, "test": test,
            "meta": {"type": "random", "seed": seed,
                     "val_frac": val_frac, "test_frac": test_frac}}


def cold_split(df: pd.DataFrame, *, by="drug_id", val_frac=0.1, test_frac=0.2, seed=42) -> dict:
    """Entity-cold split: entities in test/val never appear in train.

    by='drug_id' -> drug-cold ; 'protein_id' -> target-cold ;
    'scaffold_smiles' -> scaffold-cold.
    """
    if by not in df.columns:
        raise ValueError(f"cold_split: column {by!r} not in dataframe")
    groups = df[by].astype(str).tolist()
    train_g, val_g, test_g = _assign_groups(groups, val_frac, test_frac, seed)
    train, val, test = [], [], []
    for i, g in enumerate(groups):
        if g in test_g:
            test.append(i)
        elif g in val_g:
            val.append(i)
        else:
            train.append(i)
    return {"train": train, "val": val, "test": test,
            "meta": {"type": f"cold:{by}", "seed": seed,
                     "val_frac": val_frac, "test_frac": test_frac,
                     "n_groups": len(set(groups))}}


def cluster_cold_split(
    df: pd.DataFrame, *, entity="drug", val_frac=0.1, test_frac=0.2, seed=42,
    drug_threshold=0.9,
) -> dict:
    """Cluster-based cold split: hold out whole SIMILARITY CLUSTERS, not raw IDs.

    ID-based cold splits leak because different IDs can be near-duplicate drugs
    (Tanimoto >= threshold) or homologous proteins. Clustering first (Butina for
    drugs, MinHash-LSH for proteins) and holding out whole clusters closes that
    leak. This is the defensible cold protocol (cf. the DrugBAN reusability study).
    """
    if entity == "drug":
        # Connected components at the auditor's near-dup threshold (single-linkage)
        # => cross-boundary near-dup/connectivity leakage is provably zero.
        from esp_dti.molecular.fingerprints import tanimoto_components

        uniq = df.drop_duplicates("drug_id")[["drug_id", "drug_smiles", "connectivity_key"]]
        clu = tanimoto_components(uniq["drug_smiles"].tolist(), threshold=drug_threshold)
        # Also merge molecules sharing an InChI connectivity block (tautomers /
        # stereoisomers): their fingerprints can differ yet the auditor's
        # connectivity check treats them as the same skeleton. Union so the split
        # agrees with that check by construction.
        clu = _merge_labels_by_key(clu, uniq["connectivity_key"].tolist())
        cmap = dict(zip(uniq["drug_id"].astype(str), clu))
        groups = df["drug_id"].astype(str).map(cmap).tolist()
    elif entity == "protein":
        # MinHash-LSH clustering with the SHARED homology params/seed the auditor
        # uses => cross-boundary homology-cluster sharing is provably zero.
        from esp_dti.protein.similarity import (
            HOMOLOGY_BANDS,
            HOMOLOGY_NUM_PERM,
            HOMOLOGY_SEED,
            minhash_clusters,
        )

        uniq = df.drop_duplicates("protein_id")[["protein_id", "sequence"]]
        clu = minhash_clusters(uniq["sequence"].tolist(), num_perm=HOMOLOGY_NUM_PERM,
                               bands=HOMOLOGY_BANDS, seed=HOMOLOGY_SEED)
        cmap = dict(zip(uniq["protein_id"].astype(str), clu))
        groups = df["protein_id"].astype(str).map(cmap).tolist()
    else:
        raise ValueError("entity must be 'drug' or 'protein'")

    train_g, val_g, test_g = _assign_groups(groups, val_frac, test_frac, seed)
    train, val, test = [], [], []
    for i, g in enumerate(groups):
        (test if g in test_g else val if g in val_g else train).append(i)
    return {"train": train, "val": val, "test": test,
            "meta": {"type": f"cluster_cold:{entity}", "seed": seed,
                     "val_frac": val_frac, "test_frac": test_frac,
                     "n_clusters": len(set(groups))}}


def joint_cold_split(df: pd.DataFrame, *, val_frac=0.1, test_frac=0.2, seed=42) -> dict:
    """Both-cold: hold out a set of drugs AND a set of targets.

    test  = pairs whose drug AND protein are both held out
    train = pairs whose drug AND protein are both in the seen sets
    val   = seen-seen pairs carved out at random (small)
    Pairs that mix seen/unseen are DROPPED (ambiguous regime), and that count is
    reported so the shrinkage is visible.
    """
    drugs = df["drug_id"].astype(str)
    prots = df["protein_id"].astype(str)
    _, _, test_drugs = _assign_groups(drugs.tolist(), 0.0, test_frac, seed)
    _, _, test_prots = _assign_groups(prots.tolist(), 0.0, test_frac, seed + 1)

    train, val, test, dropped = [], [], [], 0
    rng = _random.Random(seed + 2)
    for i in range(len(df)):
        d_unseen = drugs.iloc[i] in test_drugs
        p_unseen = prots.iloc[i] in test_prots
        if d_unseen and p_unseen:
            test.append(i)
        elif not d_unseen and not p_unseen:
            (val if rng.random() < val_frac else train).append(i)
        else:
            dropped += 1
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test),
            "meta": {"type": "joint_cold", "seed": seed, "dropped_mixed": dropped,
                     "val_frac": val_frac, "test_frac": test_frac}}


def _butina_clusters(smiles: Iterable[str], cutoff=0.6, radius=2, n_bits=2048):
    """Butina clustering on Morgan fingerprints. Returns list-aligned cluster ids."""
    from rdkit.ML.Cluster import Butina

    from esp_dti.molecular.fingerprints import morgan_fp
    from rdkit import DataStructs

    smiles = list(smiles)
    fps = [morgan_fp(s, radius=radius, n_bits=n_bits) for s in smiles]
    valid = [i for i, f in enumerate(fps) if f is not None]
    dists = []
    for a in range(len(valid)):
        for b in range(a):
            sim = DataStructs.TanimotoSimilarity(fps[valid[a]], fps[valid[b]])
            dists.append(1.0 - sim)
    clusters = Butina.ClusterData(dists, len(valid), cutoff, isDistData=True)
    cid = {}
    for ci, members in enumerate(clusters):
        for m in members:
            cid[valid[m]] = ci
    # unfingerprintable items each get a singleton cluster id
    nxt = len(clusters)
    out = []
    for i in range(len(smiles)):
        if i in cid:
            out.append(cid[i])
        else:
            out.append(nxt)
            nxt += 1
    return out


def cross_domain_split(
    df: pd.DataFrame, *, source_frac=0.6, seed=42,
    drug_cutoff=0.6, prot_bands=16, prot_num_perm=64,
) -> dict:
    """DrugBAN-style cluster split with disjoint cluster support across domains.

    Cluster drugs (ECFP4 Butina) and proteins (k-mer greedy). Assign clusters to
    source vs target domains. train = source-source pairs; test = target-target
    pairs; val carved from source. Mixed pairs are dropped (reported).
    Requires RDKit for drug clustering.
    """
    uniq_drugs = df.drop_duplicates("drug_id")[["drug_id", "drug_smiles"]]
    uniq_prots = df.drop_duplicates("protein_id")[["protein_id", "sequence"]]

    from esp_dti.protein.similarity import minhash_clusters

    d_clu = _butina_clusters(uniq_drugs["drug_smiles"].tolist(), cutoff=drug_cutoff)
    p_clu = minhash_clusters(uniq_prots["sequence"].tolist(),
                             num_perm=prot_num_perm, bands=prot_bands, seed=seed)
    drug_cluster = dict(zip(uniq_drugs["drug_id"].astype(str), d_clu))
    prot_cluster = dict(zip(uniq_prots["protein_id"].astype(str), p_clu))

    rng = _random.Random(seed)
    d_clusters = sorted(set(d_clu)); rng.shuffle(d_clusters)
    p_clusters = sorted(set(p_clu)); rng.shuffle(p_clusters)
    d_src = set(d_clusters[: int(round(len(d_clusters) * source_frac))])
    p_src = set(p_clusters[: int(round(len(p_clusters) * source_frac))])

    train, val, test, dropped = [], [], [], 0
    rng2 = _random.Random(seed + 7)
    for i in range(len(df)):
        d = drug_cluster[str(df["drug_id"].iloc[i])]
        p = prot_cluster[str(df["protein_id"].iloc[i])]
        in_src = (d in d_src) and (p in p_src)
        in_tgt = (d not in d_src) and (p not in p_src)
        if in_tgt:
            test.append(i)
        elif in_src:
            (val if rng2.random() < 0.125 else train).append(i)
        else:
            dropped += 1
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test),
            "meta": {"type": "cross_domain", "seed": seed, "source_frac": source_frac,
                     "n_drug_clusters": len(set(d_clu)),
                     "n_protein_clusters": len(set(p_clu)),
                     "dropped_mixed": dropped}}
