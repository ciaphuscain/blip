"""Approximate protein sequence similarity for the leakage auditor (M1).

A proper audit uses MMseqs2 / BLAST global or local identity. That needs an
external binary not present in a minimal CPU environment, so M1 ships a
dependency-free k-mer (Jaccard) approximation to FLAG likely homology across
splits. It is intentionally conservative (recall-oriented): a high k-mer Jaccard
reliably indicates high identity; a low value does not guarantee dissimilarity.

MMseqs2 upgrade hook: ``mmseqs_identity_available()`` + a thin wrapper are
planned for M1+/M4 so the auditor can swap in true identity when the binary is
installed. Until then the report labels results as 'approximate (k-mer Jaccard)'.
"""

from __future__ import annotations

import shutil
from functools import lru_cache


# Shared homology-clustering parameters, used IDENTICALLY by the cluster-cold
# split and the leakage auditor so they agree by construction. MinHash signatures
# are per-sequence and deterministic given the seed, so clustering a subset is a
# refinement of clustering the whole set -> holding out whole clusters makes the
# auditor's cross-boundary check provably zero.
HOMOLOGY_NUM_PERM = 64
HOMOLOGY_BANDS = 16
HOMOLOGY_SEED = 1234


def mmseqs_available() -> bool:
    """True iff an mmseqs binary is on PATH (true-identity upgrade path)."""
    return shutil.which("mmseqs") is not None


@lru_cache(maxsize=100_000)
def _kmer_set(seq: str, k: int = 4) -> frozenset:
    if len(seq) < k:
        return frozenset({seq})
    return frozenset(seq[i : i + k] for i in range(len(seq) - k + 1))


def kmer_jaccard(seq_a: str, seq_b: str, k: int = 4) -> float:
    """Jaccard similarity of k-mer sets. Fast proxy for sequence identity."""
    a, b = _kmer_set(seq_a, k), _kmer_set(seq_b, k)
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def minhash_clusters(
    seqs, *, k: int = 4, num_perm: int = 64, bands: int = 16, seed: int = 1
) -> list[int]:
    """Fast approximate homology clustering via MinHash + LSH banding.

    Returns a list-aligned cluster id per sequence. Sequences whose k-mer sets
    are similar (roughly Jaccard >= (1/bands)^(bands/num_perm)) land in the same
    cluster. O(n * num_perm) with numpy, not O(n^2). Approximate — MMseqs2 is the
    accurate upgrade (see mmseqs_available); documented as approximate in reports.
    """
    import numpy as np

    seqs = list(seqs)
    n = len(seqs)
    if n == 0:
        return []
    rng = np.random.default_rng(seed)
    mask = (1 << 32) - 1
    a = rng.integers(1, mask, size=num_perm, dtype=np.int64)
    b = rng.integers(0, mask, size=num_perm, dtype=np.int64)

    # MinHash signature per sequence.
    sig = np.full((n, num_perm), mask, dtype=np.int64)
    for i, s in enumerate(seqs):
        kms = _kmer_set(s, k)
        if not kms:
            continue
        h = np.fromiter((hash(km) & mask for km in kms), dtype=np.int64, count=len(kms))
        # (num_perm x n_kmers) permuted hashes, min over kmers
        permuted = (a[:, None] * h[None, :] + b[:, None]) & mask
        sig[i] = permuted.min(axis=1)

    # LSH banding + union-find on sequences sharing any band bucket.
    rows = max(1, num_perm // bands)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    for band in range(bands):
        buckets: dict = {}
        lo = band * rows
        hi = min(lo + rows, num_perm)
        for i in range(n):
            key = (band, tuple(sig[i, lo:hi].tolist()))
            if key in buckets:
                union(i, buckets[key])
            else:
                buckets[key] = i

    # Relabel roots to contiguous cluster ids.
    relabel: dict = {}
    out = []
    for i in range(n):
        r = find(i)
        if r not in relabel:
            relabel[r] = len(relabel)
        out.append(relabel[r])
    return out


def max_jaccard_to_set(query: str, refs, k: int = 4) -> float:
    """Highest k-mer Jaccard between a query sequence and a set of references."""
    best = 0.0
    qs = _kmer_set(query, k)
    if not qs:
        return 0.0
    for r in refs:
        rs = _kmer_set(r, k)
        union = len(qs | rs)
        if not union:
            continue
        j = len(qs & rs) / union
        if j > best:
            best = j
            if best >= 1.0:
                break
    return best
