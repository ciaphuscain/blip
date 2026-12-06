"""Molecular processing: standardization, featurization, graph construction.

Planned (M1): RDKit-based SMILES validation, salt/fragment stripping, charge
normalization, documented tautomer canonicalization, stereochemistry-preserving
dedup via InChIKey, Morgan/MACCS/descriptor featurization (to match the ESP-DTI
baseline drug encoder), and optional atom/bond graph construction for the
graph-pathway extension. RDKit is an optional ('ml-cpu') dependency.
"""
