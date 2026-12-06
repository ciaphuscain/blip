"""Molecular standardization + fingerprint tests (require RDKit)."""

import pytest

pytest.importorskip("rdkit")

from esp_dti.molecular.standardize import standardize_smiles  # noqa: E402
from esp_dti.molecular import fingerprints as fp  # noqa: E402


def test_benzene_canonicalizes():
    r = standardize_smiles("c1ccccc1")
    assert r.ok and r.inchikey and r.connectivity_key
    assert r.canonical_smiles == standardize_smiles("C1=CC=CC=C1").canonical_smiles


def test_invalid_smiles_fails_gracefully():
    r = standardize_smiles("this is not smiles")
    assert not r.ok and r.reason == "unparseable_smiles"


def test_empty_input_fails():
    assert not standardize_smiles("").ok
    assert not standardize_smiles(None).ok


def test_salt_is_stripped_to_parent():
    # sodium acetate -> acetate/acetic parent; Na counterion removed
    salt = standardize_smiles("CC(=O)[O-].[Na+]", strip_salts=True)
    free = standardize_smiles("CC(=O)O")
    assert salt.ok and free.ok
    assert "Na" not in salt.canonical_smiles
    assert salt.connectivity_key == free.connectivity_key


def test_stereoisomers_not_collapsed_by_default():
    # Default (tautomer OFF) must preserve stereochemistry: hard invariant.
    r_ala = standardize_smiles("C[C@@H](N)C(=O)O")
    s_ala = standardize_smiles("C[C@H](N)C(=O)O")
    assert r_ala.ok and s_ala.ok
    assert "@" in r_ala.canonical_smiles  # stereo retained
    assert r_ala.inchikey != s_ala.inchikey          # distinct full InChIKey
    assert r_ala.connectivity_key == s_ala.connectivity_key  # same skeleton


def test_tautomer_canonicalization_never_silently_drops_stereo():
    # With tautomer ON, RDKit would strip alanine's stereocenter; our guard must
    # skip the transform and flag it rather than collapse the stereoisomer.
    r = standardize_smiles("C[C@@H](N)C(=O)O", canonical_tautomer=True)
    assert r.ok
    assert "@" in r.canonical_smiles
    assert "tautomer_skipped_stereo_loss" in r.flags


def test_scaffold_extraction():
    r = standardize_smiles("O=C(C)Oc1ccccc1C(=O)O")  # aspirin
    assert r.ok and r.scaffold_smiles  # has a benzene scaffold


def test_tanimoto_self_is_one():
    f = fp.morgan_fp("CCO")
    assert f is not None
    assert fp.tanimoto(f, f) == pytest.approx(1.0)


def test_tanimoto_distinct_below_one():
    a = fp.morgan_fp("CCO")
    b = fp.morgan_fp("c1ccccc1")
    assert fp.tanimoto(a, b) < 1.0
