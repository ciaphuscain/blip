# M7 — ESP-DTI-Eval: Independent Evaluation + Validated Docking: Report

Status: complete (CPU). M7 builds ESP-DTI-Eval, the third subsystem: an
**independent** evaluator that scores and ranks candidate molecules on chemistry,
drug-likeness, synthetic accessibility, ADMET-oriented rules, and a geometric
docking proxy — with the docking proxy gated behind an explicit validation step.
The exit criteria — *evaluator reproducible; limitations documented; docking
validated before ranking* — are met.

**Independence (by design).** `esp_dti.dti_eval` shares no parameters, training
data, or learned components with ESP-DTI-Gen. It consumes molecules (SMILES / an
RDKit mol, optionally a 3D pose) and a pocket as plain geometry. This keeps
evaluation from rubber-stamping the generator.

**Honesty up front.** No docking *engine* (Vina/smina/gnina) is installed here,
so "docking" is a transparent geometric **pose-score proxy**, not a search and
not an affinity. It is allowed to influence ranking only after passing a
native-pose-recognition gate. Chemistry/QED/SA/ADMET are real RDKit computations
(SA is the Ertl & Schuffenhauer score shipped with RDKit). Composite ranking
weights are a **documented default heuristic, not a learned optimum**; every raw
sub-score is reported so a user can re-rank.

## What M7 delivers (`esp_dti.dti_eval`)

- `chem.py` — validity (sanitization), QED, a descriptor panel (MW, logP, TPSA,
  HBD/HBA, rotatable bonds, aromatic rings, fraction Csp3, formal charge, heavy
  atoms), Lipinski Ro5 + Veber rules, and **PAINS** structural alerts (RDKit
  `FilterCatalog`).
- `sa.py` — Ertl synthetic-accessibility score (RDKit Contrib `sascorer`), loaded
  lazily with graceful degradation if Contrib data is absent (`available()`).
- `admet.py` — ADMET-oriented property panel + named developability rules
  (Ro5, Veber, Ghose, lead-likeness) and coarse, explicitly-labeled
  GI-absorption / BBB heuristics. No ADMET model is trained.
- `docking.py` — `ExternalDockingEngine` (shells to a real engine if one is on
  PATH; unavailable here), a truncated 12-6 Lennard-Jones **pose-score proxy**
  (bounded clash term), decoy generation, and `validate_proxy` (native-pose
  recognition) with a pass/fail gate.
- `rank.py` — transparent ranking: per-candidate composite over the signals each
  candidate actually has (docking weight redistributed when there is no pose),
  docking included only if validated, invalid candidates kept and ranked last.
- `scripts/run_m7.py` — driver: validate docking, then evaluate + rank
  (run with `-I`).

All CPU; RDKit-only.

## Docking: validation before ranking (the exit criterion)

The proxy scores a *given* pose by ligand–pocket van der Waals complementarity:
a bounded 12-6 LJ sum, −1 per pair at contact, a capped penalty for overlaps,
normalized by ligand size (higher = better). Before it may rank anything we test
whether it recognizes native poses: for each of the 6 RCSB complexes, score the
native co-crystal pose vs. 20 randomly displaced rigid decoys.

| Metric | Result | Gate |
|---|---|---|
| mean fraction of decoys scoring below native | **1.00** | ≥ 0.75 |
| complexes where native pose is the single best | **1.00 (6/6)** | ≥ 0.66 |
| **validation** | **PASSED** | — |

**A design note, reported because it matters.** The *first* proxy tried —
rewarding contacts with a weak, bounded clash term — **failed** this gate
(decoys jammed against a pocket wall outscored the native: mean frac-below 0.08,
native-best 0/6). The gate did its job: a plausible-looking score with no real
pose-discrimination was caught and rejected. Switching to a clash-dominated
truncated-LJ form (bounded repulsion) fixed it. This is exactly why "validate
before ranking" is a hard requirement, not a formality.

Caveat: here the proxy is validated on the same complexes whose native ligands
are later ranked. Fine for a demonstration; a real pipeline validates on
held-out complexes. And native-pose recognition shows the score can tell a bound
pose from a displaced one — it does **not** establish affinity prediction, which
this proxy does not claim.

## Ranking demonstration

A mixed candidate set, nothing hidden: the 6 native co-crystal ligands (each with
its pose, so docking applies against its own pocket), plus pose-free reference
molecules and deliberate edge cases. Composite is higher-is-better; invalid kept
last.

| rank | candidate | composite | QED | SA | docking | flags |
|---|---|---|---|---|---|---|
| 1 | native_3PBL | 0.839 | 0.836 | 2.93 | 7.51 | — |
| 2 | native_2RH1 | 0.833 | 0.655 | 2.60 | 8.09 | — |
| 3 | native_1STP | 0.739 | 0.494 | 3.64 | 8.48 | — |
| 4 | ref_caffeine | 0.690 | 0.539 | 2.30 | — | no_docking_term |
| 5 | native_1IEP | 0.624 | 0.389 | 2.33 | 7.58 | — |
| 6 | ref_benzoquinone | 0.564 | 0.417 | 2.36 | — | **pains:1**, no_docking_term |
| 7 | native_3ERT | 0.553 | 0.503 | 2.14 | 6.03 | — |
| 8 | edge_methane | 0.453 | 0.360 | 7.33 | — | no_docking_term |
| 9 | native_4DKL | 0.422 | 0.555 | 5.25 | 4.24 | — |
| 10 | edge_invalid | n/a | — | — | — | **invalid** |

Reads sensibly: small drug-like ligands with good complementarity rank high;
imatinib (1IEP, large, low QED) mid; BF0 (4DKL, hard to synthesize, SA 5.25, weak
complementarity) low; the PAINS quinone is flagged; methane is kept but scores
poorly; the invalid SMILES is kept, flagged, and placed last — **no candidate is
silently dropped**. Pose-free candidates are scored on their available signals
with the docking weight redistributed, not penalized as "docks worst".

Artifacts: `docs/experiments/m7-runs/rcsb-demo.json` (full validation detail +
per-candidate panels + composites + weights).

## Honest limitations

1. **No docking engine** — docking is a geometric pose-score proxy, not a search
   and not an affinity. The `ExternalDockingEngine` path exists for a real engine
   to drop in. The proxy scores only a *given* pose; it cannot pose a bare SMILES.
2. **Validation overlaps the ranked set** — demonstration only; use held-out
   complexes in production. Native-pose recognition ≠ affinity prediction.
3. **ADMET is rules, not models** — interpretable thresholds correlated with
   developability, not trained ADMET predictors; the BBB/GI heuristics are coarse
   and labeled so.
4. **Composite weights are a heuristic**, not learned or validated; provided as a
   convenience with all raw sub-scores exposed for re-ranking.
5. **Connectivity-level inputs** — generated candidates (from M6) currently decode
   to single-bond graphs, so bond-order-sensitive descriptors on *generated*
   molecules inherit that limitation; here the demonstration ranks real ligands
   with correct bond orders.

## Tests

`tests/test_eval_m7.py` — 13 tests: chem panel + invalid-SMILES verdict, PAINS
flagging, SA availability+range, ADMET rules, pose-score native>displaced +
empty-input, `validate_proxy` pass + decoy generation, external-engine
unavailability, ranking keeps-invalid-last + ordering, docking-excluded-when-
unvalidated, and pose-free weight redistribution. Full suite: **112 passed**.

## Handoff to M8

- Wire generate → evaluate end-to-end: M6 generates pose-carrying candidates;
  M7 evaluates and ranks them, hiding no invalid/low-quality output (M8 exit).
- Drop in a real docking engine behind `ExternalDockingEngine` and re-validate
  on held-out complexes.
