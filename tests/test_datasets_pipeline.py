"""End-to-end M1 data pipeline tests on a chemistry fixture (requires RDKit)."""

import pandas as pd
import pytest

pytest.importorskip("rdkit")

from esp_dti.datasets.standardize_dataset import standardize_dataset  # noqa: E402
from esp_dti.datasets.splits import (  # noqa: E402
    cluster_cold_split,
    cold_split,
    joint_cold_split,
    random_split,
)
from esp_dti.datasets.leakage import audit_split  # noqa: E402
from esp_dti.datasets.manifest import SplitManifest  # noqa: E402

# A dozen real drug-like SMILES.
DRUGS = [
    "CC(=O)Oc1ccccc1C(=O)O",            # aspirin
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",     # caffeine
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",       # ibuprofen
    "c1ccccc1",                          # benzene
    "CCO",                               # ethanol
    "CC(=O)Nc1ccc(O)cc1",               # paracetamol
    "OC(=O)c1ccccc1O",                  # salicylic acid
    "C1=CC=C(C=C1)C=O",                 # benzaldehyde
    "CN1CCC[C@H]1c1cccnc1",             # nicotine
    "Cn1cnc2c1c(=O)[nH]c(=O)n2C",       # theophylline
    "CC(C)NCC(O)c1ccc(O)c(O)c1",        # isoproterenol
    "COc1ccc2cc(ccc2c1)C(C)C(=O)O",     # naproxen
]

# Four short real-ish protein sequences (distinct families).
PROTS = [
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR",
    "MGSSHHHHHHSSGLVPRGSHMRGPNPTAASLEASAGPFTVRSFTVSRPSGYGAGTVYYPTNAGGTVGAIAIVPGYTARQ",
    "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
    "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPN",
]


def make_fixture() -> pd.DataFrame:
    rows = []
    for di, smi in enumerate(DRUGS):
        for pi, seq in enumerate(PROTS):
            label = (di + pi) % 2  # deterministic mix of 0/1
            rows.append({"smiles": smi, "sequence": seq, "label": label})
    # a deliberate duplicate row and a deliberate label conflict
    rows.append({"smiles": DRUGS[0], "sequence": PROTS[0], "label": rows[0]["label"]})   # dup
    rows.append({"smiles": DRUGS[1], "sequence": PROTS[1], "label": 1 - ((1 + 1) % 2)})  # conflict
    # an invalid drug and an invalid protein (should be dropped)
    rows.append({"smiles": "not_a_molecule", "sequence": PROTS[0], "label": 1})
    rows.append({"smiles": DRUGS[2], "sequence": "XXXX123", "label": 0})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def standardized():
    df, report = standardize_dataset(make_fixture(), dataset_name="fixture")
    return df.reset_index(drop=True), report


def test_standardization_drops_invalid_and_counts(standardized):
    df, report = standardized
    assert report.n_drug_fail == 1 and report.n_protein_fail == 1
    assert report.n_unique_drugs == len(DRUGS)
    assert report.n_unique_proteins == len(PROTS)
    assert report.n_duplicate_pair_rows >= 1
    assert report.n_conflicting_pairs >= 1
    assert 0.0 < report.positive_prevalence < 1.0


def test_pair_dedup_removes_duplicate_pairs(standardized):
    df, report = standardized
    # After dedup there must be exactly one row per (drug_id, protein_id).
    assert report.n_rows_after_dedup == len(df)
    pairs = list(zip(df["drug_id"], df["protein_id"]))
    assert len(pairs) == len(set(pairs))


def test_random_split_covers_all_rows(standardized):
    df, _ = standardized
    sp = random_split(df, val_frac=0.1, test_frac=0.2, seed=1)
    assert len(sp["train"]) + len(sp["val"]) + len(sp["test"]) == len(df)
    assert not (set(sp["train"]) & set(sp["test"]))


def test_drug_cold_has_no_compound_leakage(standardized):
    df, _ = standardized
    sp = cold_split(df, by="drug_id", val_frac=0.1, test_frac=0.3, seed=3)
    assert sp["test"], "cold split produced empty test"
    rep = audit_split(df, sp, dataset="fixture")
    # the whole point: no shared compound across the boundary, and it passes
    comp = next(f for f in rep.findings if f["check"] == "compound_exact")
    assert comp["count"] == 0
    assert rep.passed


def test_target_cold_has_no_protein_leakage(standardized):
    df, _ = standardized
    sp = cold_split(df, by="protein_id", val_frac=0.0, test_frac=0.25, seed=5)
    rep = audit_split(df, sp, dataset="fixture")
    prot = next(f for f in rep.findings if f["check"] == "protein_exact")
    assert prot["count"] == 0


def test_auditor_flags_injected_leakage_as_critical(standardized):
    df, _ = standardized
    # Force a leaky "drug-cold" split: put the SAME drug's rows in both sides.
    drug0 = df.index[df["drug_id"] == df["drug_id"].iloc[0]].tolist()
    leaky = {"train": drug0[:1], "val": [], "test": drug0[1:2] or drug0[:1],
             "meta": {"type": "cold:drug_id"}}
    rep = audit_split(df, leaky, dataset="fixture")
    assert not rep.passed  # compound_exact overlap must be CRITICAL here


def test_manifest_round_trip_and_verify(standardized, tmp_path):
    df, _ = standardized
    sp = cold_split(df, by="drug_id", test_frac=0.3, seed=7)
    man = SplitManifest.create("fixture", df, sp)
    p = man.save(tmp_path)
    assert p.exists() and man.verify_against(df)


def test_duplicate_pairs_across_boundary_is_critical():
    # Keep duplicate pairs (dedup OFF) so copies can land on both sides.
    raw = pd.DataFrame([
        {"smiles": DRUGS[0], "sequence": PROTS[0], "label": 1},
        {"smiles": DRUGS[0], "sequence": PROTS[0], "label": 1},  # exact duplicate pair
    ])
    df, _ = standardize_dataset(raw, dataset_name="dup", deduplicate_pairs=False)
    df = df.reset_index(drop=True)
    assert len(df) == 2
    leaky = {"train": [0], "val": [], "test": [1], "meta": {"type": "random"}}
    rep = audit_split(df, leaky, dataset="dup")
    dup = next(f for f in rep.findings if f["check"] == "duplicate_pairs")
    assert dup["severity"] == "CRITICAL" and dup["count"] >= 1


def test_cluster_cold_split_runs_and_partitions(standardized):
    df, _ = standardized
    sp = cluster_cold_split(df, entity="drug", test_frac=0.3, seed=11)
    assert sp["meta"]["type"] == "cluster_cold:drug"
    assert not (set(sp["train"]) & set(sp["test"]))
    sp2 = cluster_cold_split(df, entity="protein", test_frac=0.3, seed=11)
    assert sp2["meta"]["type"] == "cluster_cold:protein"


def test_minhash_clusters_groups_similar_sequences():
    from esp_dti.protein.similarity import minhash_clusters
    base = PROTS[0]
    near = base[:-3] + "AAA"      # 3-residue tail change -> highly similar
    far = "GGGG" * 20            # unrelated
    ids = minhash_clusters([base, near, far, base], num_perm=64, bands=16, seed=1)
    assert ids[0] == ids[3]       # identical sequences cluster together
    assert ids[0] == ids[1]       # near-identical clusters with base
    assert ids[2] != ids[0]       # unrelated sequence is separate
