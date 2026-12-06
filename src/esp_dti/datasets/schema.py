"""Normalized DTI dataset schema (M1).

A raw dataset is any table with, at minimum, a drug SMILES column, a protein
sequence column, and a binary interaction label. Optional columns: explicit
drug/protein IDs, an affinity value + units, assay type, organism, source.

The standardized table uses these canonical columns:

  drug_id            provided ID, else the drug InChIKey (stereo-aware)
  drug_input_smiles  original SMILES
  drug_smiles        standardized isomeric canonical SMILES
  inchikey           full InChIKey (dedup key)
  connectivity_key   InChIKey first block (stereo-insensitive grouping)
  scaffold_smiles    Bemis-Murcko scaffold (for scaffold-cold split)
  protein_id         provided ID, else the sequence hash
  sequence           cleaned amino-acid sequence
  seq_hash           sha1 of the cleaned sequence (dedup key)
  seq_len            length
  label              int 0/1 (interaction label under the dataset's definition)
  label_type         'binary' | 'affinity_binarized'
  value              optional numeric affinity (preserved; NOT fabricated)
  units              optional affinity units
  source_row         index into the raw table (provenance)
"""

from __future__ import annotations

STD_COLUMNS = [
    "drug_id",
    "drug_input_smiles",
    "drug_smiles",
    "inchikey",
    "connectivity_key",
    "scaffold_smiles",
    "protein_id",
    "sequence",
    "seq_hash",
    "seq_len",
    "label",
    "label_type",
    "value",
    "units",
    "source_row",
]

# Column-name aliases accepted in raw inputs (case-insensitive).
SMILES_ALIASES = ("smiles", "drug", "compound_smiles", "canonical_smiles", "ligand")
SEQUENCE_ALIASES = ("sequence", "protein", "target_sequence", "aa_sequence", "seq")
LABEL_ALIASES = ("label", "interaction", "y", "active", "target")
DRUG_ID_ALIASES = ("drug_id", "compound_id", "molecule_id", "chembl_id", "drugbank_id")
PROTEIN_ID_ALIASES = ("protein_id", "target_id", "uniprot_id", "uniprot", "gene")
VALUE_ALIASES = ("value", "affinity", "pic50", "pkd", "pki", "y_value")
UNITS_ALIASES = ("units", "unit", "standard_units")


def _find(colmap: dict, aliases) -> str | None:
    for a in aliases:
        if a in colmap:
            return colmap[a]
    return None


def resolve_columns(columns) -> dict:
    """Map a raw table's columns onto schema roles. Raises if required missing."""
    colmap = {c.lower().strip(): c for c in columns}
    resolved = {
        "smiles": _find(colmap, SMILES_ALIASES),
        "sequence": _find(colmap, SEQUENCE_ALIASES),
        "label": _find(colmap, LABEL_ALIASES),
        "drug_id": _find(colmap, DRUG_ID_ALIASES),
        "protein_id": _find(colmap, PROTEIN_ID_ALIASES),
        "value": _find(colmap, VALUE_ALIASES),
        "units": _find(colmap, UNITS_ALIASES),
    }
    missing = [k for k in ("smiles", "sequence", "label") if resolved[k] is None]
    if missing:
        raise ValueError(
            f"Raw dataset is missing required column(s) {missing}. "
            f"Seen columns: {list(columns)}"
        )
    return resolved
