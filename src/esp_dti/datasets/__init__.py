"""Dataset ingestion, manifests, splits, and the leakage auditor.

Planned (M1): loaders for Human / C. elegans / BioSNAP / BindingDB, frozen
versioned manifests, the split generators (random, drug-cold, scaffold-cold,
target-cold, family-controlled, joint-cold, cross-domain cluster split), and the
dedicated leakage auditor that MUST run before any training.
"""
