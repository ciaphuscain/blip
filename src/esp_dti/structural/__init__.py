"""Structural ingestion for the generation track (M4).

parse (PDB atoms + RDKit ligand) -> prep (chains/altloc, waters/metals kept &
flagged) -> pocket extraction (residues within a cutoff of ligand heavy atoms)
-> quality filtering -> leakage-controlled cluster-cold splits -> frozen
manifest. RDKit-only (no Biopython/ProDy); CPU-only.
"""
