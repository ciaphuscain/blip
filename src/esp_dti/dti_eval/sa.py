"""Synthetic accessibility (M7).

Wraps the Ertl & Schuffenhauer synthetic-accessibility score (J. Cheminform.
2009) shipped with RDKit under Contrib/SA_Score. The score runs 1 (easy to
synthesize) to 10 (hard); it combines a fragment-contribution term (from a
ZINC-derived frequency database) with complexity penalties (rings, stereo,
macrocycles, size).

This is a heuristic retrosynthetic-complexity proxy, not a route prediction. It
is loaded lazily and the Contrib path is resolved at import time; if RDKit is
built without the Contrib data, `available()` is False and callers degrade
gracefully rather than fabricate a score.
"""

from __future__ import annotations

import os
import sys

_SASCORER = None
_LOAD_ERROR: str | None = None


def _load():
    global _SASCORER, _LOAD_ERROR
    if _SASCORER is not None or _LOAD_ERROR is not None:
        return
    try:
        from rdkit.Chem import RDConfig

        sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if sa_dir not in sys.path:
            sys.path.append(sa_dir)
        import sascorer  # type: ignore

        _SASCORER = sascorer
    except Exception as e:  # noqa: BLE001
        _LOAD_ERROR = f"{type(e).__name__}: {e}"


def available() -> bool:
    _load()
    return _SASCORER is not None


def load_error() -> str | None:
    _load()
    return _LOAD_ERROR


def synthetic_accessibility(mol) -> float | None:
    """SA score in [1, 10] (lower = easier). None if the scorer is unavailable
    or the molecule cannot be scored."""
    _load()
    if _SASCORER is None or mol is None:
        return None
    try:
        return round(float(_SASCORER.calculateScore(mol)), 3)
    except Exception:  # noqa: BLE001
        return None
