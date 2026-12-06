# M8 — Integrated generate→evaluate Pipeline: Report

Status: complete (CPU). M8 wires the three subsystems into one reproducible
workflow: ESP-DTI-Gen (M6) proposes pocket-conditioned 3D candidates, the
pipeline decodes them to molecules, and ESP-DTI-Eval (M7) scores and ranks them
independently — emitting per-pocket candidate reports with provenance. The exit
criterion — *the pipeline runs without hiding invalid candidates or failures* —
is met and, importantly, demonstrated by what the reports actually show.

## What M8 delivers

- `esp_dti/pipeline.py` — formal, minimal interfaces:
  - `SupportsSample` Protocol (the only thing the pipeline needs from a
    generator), keeping generator and evaluator decoupled.
  - `Provenance.capture` — git commit, `numpy`/`torch`/`rdkit` versions, seed,
    generator config, decoder name, timestamp, and honesty notes.
  - `CandidateRecord` / `PocketReport` — structured, serializable records.
  - `run_generate_evaluate(...)` — per pocket: sample → decode → evaluate → rank
    → report. Validates the docking proxy once (on the examples' native poses)
    and uses docking only if it passed.
  - `report_to_markdown(...)` — a human-readable per-pocket table.
- `scripts/run_m8.py` — the end-to-end driver (reads PDB/SDF as data; run `-I`);
  writes JSON (full detail) and Markdown.

## The exit criterion, demonstrated

Run: flow generator, 6 RCSB pockets, 6 candidates each + the native ligand as a
reference, docking proxy validated (6/6). Every pocket's report shows the same
honest ordering:

| pocket | connectivity-valid rate | native rank | best generated rank |
|---|---|---|---|
| 1IEP, 1STP, 2RH1, 3ERT, 3PBL, 4DKL | 1.00 | **#1** | **#2** |

Example (1IEP / imatinib pocket), top of the ranked list:

| rank | candidate | source | QED | SA | docking | composite |
|---|---|---|---|---|---|---|
| 1 | 1IEP_native | native | 0.39 | **2.33** | **7.58** | 0.687 |
| 2 | 1IEP_gen3 | generated | 0.67 | 5.70 | 2.13 | 0.569 |
| 3 | 1IEP_gen0 | generated | 0.39 | 7.85 | 1.81 | 0.427 |
| … | (3 more generated) | generated | … | 7.4–8.8 | −1.6…−0.8 | 0.36–0.42 |

The evaluator — with no knowledge that these came from the generator — ranks the
real drug first and the generated candidates below it, for the right reasons:
generated "molecules" decode to single-bond connectivity graphs that are
**synthetically implausible** (SA 5.7–8.8 vs. imatinib's 2.33) and have **poor
pocket complementarity** (docking proxy 2.1 down to −1.6 vs. native's 7.58).

This is the milestone working as intended: the pipeline **surfaces** that
current generated output is low quality rather than flattering it. Invalid
candidates (and any decode failure) are carried through as flagged records with
their error, never dropped (unit-tested). Generation quality is reported under
**both** decoders (connectivity-valid 1.00, RDKit-perception 0.00) so the
single-bond caveat is visible in every report.

## Provenance

Each report embeds: git commit (e.g. `c8b922f…`), package versions
(numpy 2.5.3, torch 2.15.0, rdkit 2026.9.3 in this run), seed, generator config
(method/epochs/timesteps/final loss), decoder (`decode_to_mol_valence`), and the
standing honesty notes. A report is therefore reproducible and self-describing.

Artifacts: `docs/experiments/m8-runs/rcsb-demo.json` (+ `.md`).

## Honest limitations

1. **Quality ceiling is the generator's** — M8 integrates faithfully; it cannot
   make 6-complex, single-bond-graph output into good molecules. The reports show
   that plainly. Real candidates need corpus-scale training (gated) and
   bond-order modeling.
2. **Docking is the validated proxy**, not an engine; affinity is never claimed.
3. **Native reference requires a SMILES** (from SDF); without one the native is
   recorded invalid rather than guessed.
4. **One pocket at a time** — no cross-pocket candidate library or dedup yet
   (M9/»M10 territory if pursued).

## Tests

`tests/test_pipeline_m8.py` — 4 tests: provenance populated; invalid generated
candidates kept + flagged + ranked below a valid native (hides-nothing);
valid generated candidate is ranked; markdown renders. Full suite: **116 passed**.

## Handoff to M9

M9 consolidates evidence: baseline comparisons (native vs generated vs random),
leave-one-pocket-out generalization, CPU performance, and seed-variance
uncertainty — plus a claims→evidence ledger so every important claim is backed.
