"""ESP-DTI-Eval: independent computational evaluation of candidate molecules.

A deliberately **separate** subsystem: it shares no parameters, no training data,
and no learned components with ESP-DTI-Gen. It takes molecules (SMILES, or an
RDKit mol, optionally with a 3D pose) and a pocket as plain geometry, and reports
measurable, literature-grounded properties — then ranks candidates by them,
hiding nothing.

Governing principle (from the master spec): outputs are *hypotheses*, not drugs.
Every signal is labeled by what it is and is not. In particular, with no docking
engine available in this environment, the docking module is a transparent
geometric pose-scoring *proxy* that must pass an explicit validation gate
(native-pose recognition) before it is allowed to influence any ranking.

Modules:
  * chem    — sanitization/validity, QED, a descriptor panel, Lipinski/Veber,
              PAINS structural alerts.
  * sa      — synthetic accessibility (Ertl & Schuffenhauer; RDKit Contrib).
  * admet   — ADMET-oriented property panel + rule-based developability verdicts.
  * docking — engine interface + validated geometric pose-scoring proxy.
  * rank    — independent, transparent candidate ranking over validated signals.
"""
