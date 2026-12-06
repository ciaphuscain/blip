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
