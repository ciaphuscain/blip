"""Protein standardization + approximate-similarity tests (no ML stack)."""

from esp_dti.protein.standardize import standardize_sequence
from esp_dti.protein import similarity as sim


def test_valid_sequence_ok():
    r = standardize_sequence("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ")
    assert r.ok and r.length == 33 and r.seq_hash


def test_lowercase_and_whitespace_normalized():
    a = standardize_sequence("mkt ayiak\nqrq")
    b = standardize_sequence("MKTAYIAKQRQ")
    assert a.ok and b.ok and a.sequence == b.sequence and a.seq_hash == b.seq_hash


def test_invalid_residue_rejected():
    r = standardize_sequence("MKTAYIA123")
    assert not r.ok and r.reason.startswith("invalid_residues")


def test_too_short_rejected():
    assert not standardize_sequence("MK", min_len=10).ok


def test_ambiguous_flagged_but_allowed():
    r = standardize_sequence("MKTAYIAKXXQRQISFVKSHFS")
    assert r.ok and r.n_ambiguous == 2 and "ambiguous_residues" in r.flags


def test_kmer_jaccard_identity_and_distinct():
    s = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
    assert sim.kmer_jaccard(s, s) == 1.0
    other = "GGGGSSSSAAAAPPPPLLLLKKKKDDDDEEEE"
    assert sim.kmer_jaccard(s, other) < 0.2


def test_mmseqs_hook_reports_absence():
    # Just exercises the upgrade-path probe; absence is expected here.
    assert isinstance(sim.mmseqs_available(), bool)
