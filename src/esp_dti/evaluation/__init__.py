"""ESP-DTI-Eval — see `esp_dti.dti_eval` for the implementation (M7).

This M0 placeholder named the evaluator before it was built. The working
evaluator lives in `esp_dti.dti_eval`:

    chem    — validity, QED, descriptors, Lipinski/Veber, PAINS
    sa      — Ertl synthetic-accessibility score
    admet   — ADMET-oriented property panel + developability rules
    docking — engine interface + validated geometric pose-score proxy
    rank    — transparent ranking (hides no invalid candidate)

The original staged plan (BLIP-signal reuse, Vina docking, PoseBusters, OpenMM)
is partially realized: the staged structure, hard-reject-vs-soft-score split,
and a *validated* docking step are in `dti_eval`; a real docking engine and MD
are deployment add-ons (no engine is installed in this environment). The
end-to-end generate→evaluate workflow is `esp_dti.pipeline` (M8).
"""
