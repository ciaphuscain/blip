# Architecture Overview (M0)

## Dependency direction

```
            common  (device, config, seeding, run_manifest)  [torch-free]
              ^  ^  ^
   molecular ─┘  │  └─ protein
              \  │  /
             datasets  (ingest, manifests, splits, leakage audit)
                 ^
     ┌───────────┼─────────────┐
 dti_blip     dti_gen      evaluation
     └───────────┼─────────────┘
             integration  (interfaces, end-to-end pipeline)
```

- `common` depends on nothing in the project and never requires torch.
- `molecular` / `protein` depend only on `common`.
- `datasets` composes `molecular` + `protein` for standardization & auditing.
- The three subsystems depend on shared infra but not on each other.
- `integration` wires them through typed contracts (`integration/interfaces.py`);
  Gen → Eval only (no Eval → Gen training loop yet).

## Subsystem interfaces (Part VIII)

Defined as plain dataclasses in `esp_dti.integration.interfaces`:

- `BlipPrediction` — score, calibrated probability, uncertainty, OOD flag, pair
  embedding, model/preprocessing versions.
- `GenCandidate` — graph (atoms/bonds), coordinates, stereo, reconstruction
  status + failure notes, sampling metadata, model version.
- `EvalReport` — hard rejection reasons separated from soft objective scores;
  chemical/geometry/BLIP/docking/ADMET/SA/MD blocks; rank; uncertainty;
  limitations; evaluator versions.

Every contract carries version + provenance fields for end-to-end traceability.

## ESP-DTI-BLIP (M2 reproduction → M3 extensions)

Reproduction (M2): ESM-2 (frozen, cached, mean-pool + self-attn block) + RDKit
drug features (Morgan∥MACCS∥descriptors) → projection + L2-norm → symmetric
InfoNCE + PSS curriculum → concat → MLP classifier.
`L_total = L_cls + λ_clip·L_clip + λ_contrast·L_contrast`.

Extensions (M3, ablated): pair-specific bidirectional cross-attention
(drug atoms ↔ protein residues) + ITM matching head; optional graph/ChemBERTa
drug encoder; optional geometric protein pathway. **Correctness guard:** the
contrastive loss must handle false negatives (a protein binds many drugs) —
investigate multi-positive / duplicate-aware batching rather than assuming
vanilla InfoNCE is valid.

## ESP-DTI-Gen (M5–M6)

Pocket encoder (EGNN/GVP, optional ESM-2 features) + swappable generative
formulation behind one interface (start small). Molecular representation chosen
so chemical validity is built in, not left to postprocessing. SE(3)-aware with
explicit stereochemistry validation. Decisive experiment: correct vs. shuffled
vs. unconditional pocket, to prove genuine conditioning.

## ESP-DTI-Eval (M7)

Staged, independent of the generator's own objective: RDKit validity gate →
geometry/strain + PoseBusters → BLIP signal (with OOD guard; never sole ranker)
→ validated Vina docking → ADMET estimates → synthetic accessibility → optional
OpenMM. Hard rejection filters separated from soft Pareto objectives; diversity
preserved.

## What is settled vs. needs experiments

- **Settled:** three decoupled subsystems; centralized device management;
  size-profiled configs; torch-free core; frozen+cached ESM; Gen→Eval
  one-directional; validity-by-construction in Gen; docking validated before use.
- **Needs experiments:** BLIP cross-attention/ITM benefit; drug encoder choice;
  structural protein pathway; Gen generative family + molecular representation +
  conditioning mechanism; evaluator independence in practice.

## Built system (M10)

What was actually implemented across M1–M9. The evaluator lives in
`esp_dti.dti_eval` (the M0 `evaluation` package is a redirect stub) and the
end-to-end workflow in `esp_dti.pipeline` (complementing the typed contracts in
`esp_dti.integration.interfaces`).

```mermaid
flowchart TD
  subgraph D[Data + leakage control]
    CSV[DrugBAN Human CSV] --> STD[standardize + certified-clean cold splits  M1]
    PDB[RCSB PDB/SDF] --> ING[parse to prep to pocket to quality to manifest  M4]
  end
  STD --> BLIP[ESP-DTI-BLIP: DTI prediction  M2/M3]
  ING --> GEN[ESP-DTI-Gen: pocket-conditioned 3D generation  M5/M6]
  GEN -->|coords + atom types| DEC[valence-aware decoder]
  DEC --> EVAL[ESP-DTI-Eval: chem / SA / ADMET / docking  M7]
  ING -->|pocket geometry| EVAL
  EVAL --> RANK[transparent ranking]
  GEN -.-> PIPE[pipeline: generate to evaluate + provenance  M8]
  EVAL -.-> PIPE
  PIPE --> REP[candidate reports JSON + Markdown]
```

Candidate flow through the pipeline, including the places where honesty is
enforced (invalid kept, docking gated):

```mermaid
flowchart LR
  S[generated sample: coords + types] --> DD{decode to valid graph?}
  DD -->|valid| C[chem: QED / PAINS / descriptors, then SA, then ADMET]
  DD -->|invalid / decode fails| X[kept + flagged, ranked last]
  POSE[pose + pocket geometry] --> VV{docking proxy validated? native-pose recognition}
  VV -->|yes| DK[pose score enters composite]
  VV -->|no| EXc[docking excluded + flagged]
  C --> RR[composite rank over available signals]
  DK --> RR
```
