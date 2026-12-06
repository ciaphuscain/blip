"""Protein processing: sequence standardization, ESM-2 embeddings, structure.

Planned (M1/M4): UniProt-keyed sequence handling (species/isoform/construct
preserved), ESM-2 embedding extraction WITH on-disk caching so CPU runs compute
embeddings once, and (M4) structure preparation + pocket extraction for Gen.
ESM-2/torch are optional ('ml-cpu') dependencies.
"""
