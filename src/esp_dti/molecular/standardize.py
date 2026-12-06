"""RDKit-based molecular standardization (M1).

Pipeline (each step documented, failures recorded with a reason):
  parse -> sanitize -> keep largest organic fragment (salt strip)
        -> normalize/uncharge -> (optional) canonical tautomer
        -> isomeric canonical SMILES (STEREOCHEMISTRY PRESERVED)
        -> InChIKey (full) + connectivity key (first block) + Murcko scaffold.

Design notes:
  * Stereochemistry is preserved; distinct stereoisomers are NOT collapsed
    (project spec Part IV.8.2). Dedup uses the full InChIKey.
  * Tautomer canonicalization is a deliberate, documented transform. RDKit's
    canonicalizer can STRIP stereochemistry at centers it deems tautomer-labile
    (observed: both alanine enantiomers collapse to CC(N)C(=O)O). Because
    preserving stereochemistry is a hard invariant, tautomer canonicalization
    is OFF by default; when enabled it is applied only if it does not remove
    stereo, and any stereo change is recorded in ``steps`` and ``flags``.
  * This module requires RDKit (optional 'ml-cpu' extra). It imports lazily so
    the package stays importable without RDKit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any


@dataclass(frozen=True)
class StdMolecule:
    """Result of standardizing one SMILES string."""

    input_smiles: str
    ok: bool
    reason: str = ""  # failure reason when ok is False
    canonical_smiles: str | None = None  # isomeric, standardized
    inchikey: str | None = None  # full (stereo-aware) dedup key
    connectivity_key: str | None = None  # InChIKey first block (stereo-insensitive)
    scaffold_smiles: str | None = None  # Bemis-Murcko generic-free scaffold
    flags: tuple[str, ...] = ()  # e.g. "tautomer_skipped_stereo_loss"
    steps: dict[str, Any] = field(default_factory=dict)


def _rdkit():
    from rdkit import Chem
    from rdkit.Chem import MolStandardize  # noqa: F401
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    return Chem, rdMolStandardize, MurckoScaffold


@lru_cache(maxsize=4)
def _tools(use_tautomer: bool):
    Chem, rdMolStandardize, MurckoScaffold = _rdkit()
    uncharger = rdMolStandardize.Uncharger()
    normalizer = rdMolStandardize.Normalizer()
    taut = rdMolStandardize.TautomerEnumerator() if use_tautomer else None
    return Chem, rdMolStandardize, MurckoScaffold, uncharger, normalizer, taut


def _has_defined_stereo(Chem, mol) -> bool:
    """True if the molecule has any defined tetrahedral or double-bond stereo."""
    try:
        centers = Chem.FindMolChiralCenters(mol, useLegacyImplementation=False,
                                            includeUnassigned=False)
        if centers:
            return True
    except Exception:
        pass
    from rdkit.Chem import BondStereo

    return any(b.GetStereo() != BondStereo.STEREONONE for b in mol.GetBonds())


def standardize_smiles(
    smiles: str,
    *,
    strip_salts: bool = True,
    normalize_charges: bool = True,
    canonical_tautomer: bool = False,
    compute_scaffold: bool = True,
) -> StdMolecule:
    """Standardize a single SMILES. Never raises; failures come back as ok=False."""
    if smiles is None or not str(smiles).strip():
        return StdMolecule(input_smiles=smiles or "", ok=False, reason="empty_input")

    Chem, _rd, MurckoScaffold, uncharger, normalizer, taut = _tools(canonical_tautomer)
    steps: dict[str, Any] = {
        "strip_salts": strip_salts,
        "normalize_charges": normalize_charges,
        "canonical_tautomer": canonical_tautomer,
    }

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return StdMolecule(input_smiles=smiles, ok=False, reason="unparseable_smiles", steps=steps)

    try:
        if strip_salts:
            # Keep the largest organic fragment (removes counterions/solvents).
            from rdkit.Chem.MolStandardize import rdMolStandardize

            mol = rdMolStandardize.FragmentParent(mol)
            if mol is None:
                return StdMolecule(input_smiles=smiles, ok=False,
                                   reason="empty_after_fragment_parent", steps=steps)

        if normalize_charges:
            mol = normalizer.normalize(mol)
            mol = uncharger.uncharge(mol)

        flags: list[str] = []
        if canonical_tautomer and taut is not None:
            had_stereo = _has_defined_stereo(Chem, mol)
            cand = taut.Canonicalize(mol)
            if cand is not None and had_stereo and not _has_defined_stereo(Chem, cand):
                # Canonicalization would destroy stereochemistry -> skip it.
                flags.append("tautomer_skipped_stereo_loss")
                steps["tautomer_applied"] = False
            else:
                mol = cand if cand is not None else mol
                steps["tautomer_applied"] = True

        Chem.SanitizeMol(mol)

        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        if not canonical:
            return StdMolecule(input_smiles=smiles, ok=False,
                               reason="empty_canonical_smiles", steps=steps)

        inchikey = Chem.MolToInchiKey(mol) or None
        connectivity = inchikey.split("-", 1)[0] if inchikey else None

        scaffold = None
        if compute_scaffold:
            try:
                scaf = MurckoScaffold.GetScaffoldForMol(mol)
                scaffold = Chem.MolToSmiles(scaf) if scaf is not None else ""
            except Exception:
                scaffold = ""  # acyclic molecules yield empty scaffold; not an error

        return StdMolecule(
            input_smiles=smiles,
            ok=True,
            canonical_smiles=canonical,
            inchikey=inchikey,
            connectivity_key=connectivity,
            scaffold_smiles=scaffold,
            flags=tuple(flags),
            steps=steps,
        )
    except Exception as exc:  # RDKit raises various exception types
        return StdMolecule(input_smiles=smiles, ok=False,
                           reason=f"standardize_error:{type(exc).__name__}", steps=steps)


def standardize_many(smiles_list, **kwargs) -> list[StdMolecule]:
    """Standardize a list of SMILES; returns one StdMolecule per input."""
    return [standardize_smiles(s, **kwargs) for s in smiles_list]
