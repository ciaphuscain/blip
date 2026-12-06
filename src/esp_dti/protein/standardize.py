"""Protein sequence standardization (M1).

Sequence-level only; structure handling is M4. Pure Python + hashlib, so this
imports and runs with no ML stack.

  * Uppercase, strip whitespace/gaps.
  * Validate against the 20 standard amino acids; map/flag ambiguous or
    non-standard residues (B, Z, J, X, U=selenocysteine, O=pyrrolysine, *).
  * Dedup key = sha1 of the cleaned sequence.
  * UniProt ID / species / isoform are preserved by the caller; an experimental
    construct that differs from the canonical sequence is a DIFFERENT record
    (spec Part IV.8.3) — we never silently merge them.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
# Ambiguous / non-standard codes we tolerate but flag.
AMBIGUOUS_AA = set("BZJX")          # B=Asx, Z=Glx, J=Leu/Ile, X=any
NONSTANDARD_AA = set("UO")          # U=Sec, O=Pyl (real but non-canonical)
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class StdProtein:
    input_sequence: str
    ok: bool
    reason: str = ""
    sequence: str | None = None
    length: int | None = None
    seq_hash: str | None = None
    n_ambiguous: int = 0
    n_nonstandard: int = 0
    flags: tuple[str, ...] = ()


def standardize_sequence(
    sequence: str,
    *,
    min_len: int = 10,
    max_len: int | None = None,
    allow_ambiguous: bool = True,
) -> StdProtein:
    """Clean and validate one amino-acid sequence. Never raises."""
    if sequence is None or not str(sequence).strip():
        return StdProtein(input_sequence=sequence or "", ok=False, reason="empty_input")

    raw = str(sequence)
    seq = _WHITESPACE.sub("", raw).upper().replace("-", "").replace("*", "")

    if not seq:
        return StdProtein(input_sequence=raw, ok=False, reason="empty_after_clean")

    chars = set(seq)
    unknown = chars - STANDARD_AA - AMBIGUOUS_AA - NONSTANDARD_AA
    if unknown:
        return StdProtein(
            input_sequence=raw, ok=False,
            reason=f"invalid_residues:{''.join(sorted(unknown))}",
        )

    n_amb = sum(c in AMBIGUOUS_AA for c in seq)
    n_nonstd = sum(c in NONSTANDARD_AA for c in seq)
    if n_amb and not allow_ambiguous:
        return StdProtein(input_sequence=raw, ok=False, reason="ambiguous_residues")

    if len(seq) < min_len:
        return StdProtein(input_sequence=raw, ok=False, reason=f"too_short:<{min_len}")
    if max_len is not None and len(seq) > max_len:
        return StdProtein(input_sequence=raw, ok=False, reason=f"too_long:>{max_len}")

    flags = []
    if n_amb:
        flags.append("ambiguous_residues")
    if n_nonstd:
        flags.append("nonstandard_residues")

    seq_hash = hashlib.sha1(seq.encode("ascii")).hexdigest()
    return StdProtein(
        input_sequence=raw,
        ok=True,
        sequence=seq,
        length=len(seq),
        seq_hash=seq_hash,
        n_ambiguous=n_amb,
        n_nonstandard=n_nonstd,
        flags=tuple(flags),
    )


def standardize_sequences(seqs, **kwargs) -> list[StdProtein]:
    return [standardize_sequence(s, **kwargs) for s in seqs]
