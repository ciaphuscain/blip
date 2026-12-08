"""C2 / BG7: strained / exotic substructure filter for generated graphs.

The BG-gate quality screen found ~36% of de-novo graphs carry RDKit-valid but
chemically implausible motifs (3-membered unsaturated rings, allenes/cumulenes,
peroxides, phosphaalkenes). Valence legality does not forbid these. This module names
them as SMARTS and offers a reject test, used as an opt-in sampling-time constraint so
the generator can trade a little coverage for fewer strained outputs — while the
unconstrained BG-gate baseline is preserved (the constraint is off by default).

The SMARTS set is the same one the BG-gate analysis used, lifted here so it is a
single importable source of truth with a tested helper.
"""

from __future__ import annotations

from functools import lru_cache

# RDKit-valid but rarely real drug matter.
EXOTIC_SMARTS: dict[str, str] = {
    "allene_or_cumulene": "[*]=[*]=[*]",
    "peroxide": "[OX2][OX2]",
    "C=P_phosphaalkene": "[#6]=[#15]",
    "three_membered_unsaturated": "[r3]=[r3]",
    "N-N-N_chain": "[NX3,NX2][NX3,NX2][NX3,NX2]",
}


@lru_cache(maxsize=1)
def _compiled():
    from rdkit import Chem
    return {k: Chem.MolFromSmarts(v) for k, v in EXOTIC_SMARTS.items()}


def exotic_hits(mol) -> list[str]:
    """Names of exotic motifs present in an RDKit mol (empty = clean)."""
    if mol is None:
        return []
    return [k for k, patt in _compiled().items()
            if patt is not None and mol.HasSubstructMatch(patt)]


def has_exotic(mol) -> bool:
    return bool(exotic_hits(mol))
