# ESP-DTI-BLIP-Gen — build-to-completion report (C1–C5)

**Status:** CPU container, small-scale. Every number here is a plumbing/correctness
result or a small-scale measurement, **not a convergence run**. Convergence belongs on
the user's GPU with Tier 2/3 data. Nothing below claims generation *value* without the
evidence to back it; where value is GPU-gated, it is labelled as such.

This report ties together the five build groups that extend the BG-gate connectivity
fix (de-novo connected **0/102 → 102/102**, graph-first generation) toward the BLIP-Gen
stack specified in the BG0 audit (`docs/architecture/blip_gen_transition_audit.md`).

| group | what | evidence class | default path preserved? |
|---|---|---|---|
| C1 | learned graph-conditioned 3D placement (real BG6) | **real CPU evidence** | yes — ETKDG stays the `sample_3d` default |
| C2 | stereochemistry + strain constraints (BG7) | **real CPU evidence** | yes — constraints are opt-in |
| C3 | head-to-head generation benchmark (BG10/BG11) | **real CPU evidence** | n/a (measurement harness) |
| C4 | multimodal BLIP conditioning (BG1–BG4) | **correctness-tested, value GPU-gated** | yes — new package, baselines untouched |
| C5 | integration + multi-objective (BG9) + docs (BG12) | integration | yes — pocket-only remains default |

---

## C1 — Learned graph-conditioned 3D placement (BG6)

**Claim (correctness):** a learned, pocket-conditioned coordinate model places a *fixed*
generated graph in 3D such that **bonded atom pairs sit closer than non-bonded pairs** —
i.e. the placed coordinates respect the graph the generator committed to. This is the
real BG6, replacing the ETKDG *placeholder*. ETKDG remains the working default.

**How it is conditioned on the graph (not just the pocket):** the EGNN's `adj` is the
sole gate on coordinate message-passing. `GraphCond3DDenoiser` passes the ligand **bond
graph** (plus pocket proximity) as `adj` and embeds the **bond type** as a per-edge
feature, so covalent neighbours drive geometry. Atom types are *clamped* to the known
`type_idx` (we place a known graph, we do not re-sample it).

**Tests (`tests/test_graph3d.py`, all pass):** E(3)-equivariance of the coordinate
output; bonded-pairs-closer-than-non-bonded; checkpoint save/load reproduction; CPU
device. Smoke (5 epochs): loss 0.93 → 0.55; bonded mean dist 1.77 Å < non-bonded 1.92 Å.

**Evidence run:** `scripts/run_graph3d.py --epochs 400` (Kabsch RMSD vs ground-truth,
bonded-pair distance band, clash rate, and head-to-head vs the ETKDG baseline), written
to `docs/experiments/graph3d-runs/run-cpu-400.json`.

**Result** (`docs/experiments/graph3d-runs/run-cpu-400.json`, 400 epochs, n=52 train /
17 test placed, train final loss **0.187**):

| metric | learned placer | ETKDG baseline | better |
|---|---|---|---|
| bonded-pair dist (Å, mean) | 1.635 | 1.443 | ETKDG (closer to ~1.5) |
| non-bonded dist (Å, mean) | 5.237 | 6.268 | — (both ≫ bonded ✓) |
| frac bonded in 1.2–1.8 Å | 0.409 | **0.998** | ETKDG |
| clash rate | 0.003 | 0.000 | ETKDG |
| Kabsch RMSD to crystal (Å) | 3.096 | **2.450** | ETKDG |

**Honest reading — this is a negative at this scale, reported not hidden.** ETKDG beats
the learned placer on *every* geometry metric at n=52/CPU: nearly all ETKDG bonds land in
range (0.998) vs 0.409 for the learned model, and ETKDG is ~0.65 Å better on RMSD to the
crystal pose. What the learned placer *does* prove is the **mechanism**: bonded pairs
(1.635 Å) sit far closer than non-bonded (5.237 Å), clashes are near zero (0.003), and
the output is E(3)-equivariant (tested) — graph conditioning genuinely drives geometry.
But it is **not competitive** with the classical baseline here, so **ETKDG remains the
`sample_3d` default** (as it already was). Whether a learned placer closes this gap is a
GPU/scale question (n=52 on a short CPU schedule is far from convergence); the plan
committed to reporting this outcome either way, and this is it.

---

## C2 — Stereochemistry + ring/strain constraints (BG7)

Two falsifiable, CPU-measurable correctness items.

**Chirality (parity feature).** The EGNN is reflection-*invariant*, so it is
enantiomer-blind by construction (confirmed M6/M11). `stereo.signed_volume` is a
rotation-invariant, reflection-*antisymmetric* triple product; `parity_node_feature`
gives each atom the signed volume of its three lowest-index bonded neighbours (a single
canonical triple — a symmetric sum cancels on a symmetric tetrahedron). **Test
(`tests/test_stereo_strain.py`): the parity feature distinguishes a molecule from its
mirror image where squared-distance features cannot, and is zero for atoms with <3
bonded neighbours.** Behind a flag; baselines unchanged.

**Strain tail.** The BG-gate screen found a 36% strained/exotic-motif tail
(3-membered unsaturated rings, allenes/cumulenes, peroxides, C=P, N–N–N chains).
`chem_filters` encodes these as SMARTS; `GraphGenerator.sample_constrained` rejection-
samples away hits (opt-in; the BG-gate baseline number is preserved by the default
path).

**Measured before/after** (`docs/experiments/bg-gate-runs/strain-cpu.json`,
checkpoint `graphgen-cpu-300.pt`, 6 samples/pocket):

| | n valid | n exotic | exotic rate |
|---|---|---|---|
| unconstrained (baseline) | 102 | 37 | **36.3%** |
| constrained (opt-in) | 102 | 0 | **0.0%** |

**Honest reading:** the constraint drives the exotic tail to zero with coverage
preserved on this set (102/102 valid in both). It trades some chemical diversity for
plausibility; it is a *filter*, not a learned prior, and is off by default so the
measured baseline tail is never hidden.

---

## C3 — Head-to-head generation benchmark (BG10/BG11)

`src/esp_dti/dti_gen/benchmark.py` + `scripts/run_blipgen_benchmark.py` score the
graph-first `GraphGenerator` and the coordinate-diffusion `Generator` on one
scaffold-cold split, on an **identical** de-novo metric family: connected_rate,
valid_rate, uniqueness, novelty (vs the training canonical-SMILES set), plus the
independent `dti_eval` panel (QED median, SA median, PAINS rate). The one metric-
alignment caveat the code map flagged is controlled explicitly: the graph model decodes
graph-only (`connectivity="matrix"`), the diffusion model decodes from geometry
(`connectivity="geometry"`) — the benchmark records which, so the comparison is not
silently apples-to-oranges.

**Tests (`tests/test_benchmark.py`, pass):** the harness runs end-to-end on synthetic
examples and emits every metric for every model, with the same split given to all.

**Result** (`docs/experiments/blipgen-benchmark-runs/run-cpu.json`, M12 cache: 52 train /
17 test pockets × 6 samples = 102 draws per model, graph 300 ep / diffusion 400 ep, CPU,
one seed — not a convergence run):

| model | connected | valid | unique | novel | QED med | SA med | PAINS |
|---|---|---|---|---|---|---|---|
| graph-first | **1.00** | 1.00 | 0.931 | 0.931 | 0.425 | 4.01 | 6.9% |
| graph-first + strain (C2) | **1.00** | 1.00 | 0.843 | 0.833 | **0.488** | **2.84** | **0.0%** |
| coordinate-diffusion (bonds) | **0.00** | 1.00† | 0.971 | 0.971 | 0.492 | — ‡ | 0.0% |

† For coordinate-diffusion, `valid_rate` scores the **largest fragment** of each draw:
every draw yields a sanitizable piece, but **none is a single connected molecule**
(`connected_rate` 0.00). "Valid" here therefore means "its biggest fragment parses," not
"a whole molecule" — the point-cloud decoder fragments, exactly the failure graph-first
fixes. ‡ `SA median` is null because those largest fragments are too small/degenerate for
the Ertl scorer to score — consistent with heavy fragmentation.

**Honest reading.** The central result reproduces in the benchmark: **graph-first is
connected by construction (1.00) where coordinate-diffusion is 0.00** — this is the
connectivity fix, now measured head-to-head on one identical cold split. The C2 strain
constraint is a real, measurable quality trade-off: it lifts the independent panel (QED
0.425→0.488, SA 4.01→2.84 — lower is easier to make, PAINS 6.9%→0.0%) at a cost in
uniqueness/novelty (0.931→0.843 / 0.833), because rejection sampling narrows the output
set. All quality numbers are n=52/CPU small-scale and not a convergence run; the robust
claim is connectivity, not drug quality.

---

## C4 — Multimodal BLIP conditioning (BG1–BG4): correct, tested, value GPU-gated

New package `src/esp_dti/dti_blipgen/` (separate from the M2/M3 prediction `dti_blip/`,
which stays as the prediction baseline). Built to the BG0 acceptance tests. **No claim of
generation improvement without a GPU convergence run** — what is proven here is that the
modules have the *properties* the audit required.

- **`tokens.py` (BG1):** real token streams — RDKit atom features (element, degree,
  charge, hybridization, aromaticity, ring, H-count, **chirality sign**), directed bond
  index/attr, pocket structure tokens, ESM residue tokens.
- **`encoders.py` (BG1):** `MolGraphEncoder` (bond-featured MPNN) and `ProtStructEncoder`
  (distance-RBF, E(3)-invariant pocket encoder).
- **`fusion.py` (BG2):** `FusionTransformer` — token-level, modality embeddings, CLS
  pooling, key-padding masks, LayerNorm (not BatchNorm, so variable-length token batches
  are handled).
- **`pmc.py` (BG3):** `PMCHead` — contrastive, wired **non-inert**: `condition(prot)`
  returns the *same* trained protein projector that the contrastive loss updates, so
  alignment actually reaches the conditioning. (This is the explicit fix for the M3 ITC
  that was inert because its projectors never fed the classifier.)
- **`pmm.py` (BG4):** `PMMHead` — match head over fused tokens, leakage-safe cross-
  complex negatives, hard-negative mining, and `is_affinity=False` with `as_affinity()`
  raising `NotImplementedError` — an explicit guard that a match score is **never**
  presented as binding affinity (master §5.2).

**Acceptance tests (`tests/test_blipgen.py`, 12 pass):**

| property (BG0 required) | test | result |
|---|---|---|
| atom features shape + chirality sign flips for enantiomer | `test_atom_features_*` | pass |
| MolGraphEncoder permutation-equivariant | `test_mol_encoder_is_permutation_equivariant` | pass |
| MolGraphEncoder chirality-sensitive | `test_mol_encoder_is_chirality_sensitive` | pass |
| ProtStructEncoder E(3)-invariant | `test_pocket_encoder_is_e3_invariant` | pass |
| fusion ignores padding | `test_fusion_ignores_padding` | pass |
| **fused conditioning invariant to pocket rotation** (BG0 risk #4) | `test_fused_conditioning_is_invariant_to_pocket_rotation` | pass |
| **PMC non-inert** — a contrastive step moves the conditioning (BG0 risk #3) | `test_pmc_is_not_inert_contrastive_step_moves_conditioning` | pass |
| PMM prob in [0,1] **and** `as_affinity` raises | `test_pmm_probability_in_range_and_not_affinity` | pass |
| PMM negatives leakage-safe (never within-complex) | `test_pmm_negative_pairs_are_leakage_safe` | pass |
| PMM hard-negative mining never picks the true partner | `test_pmm_hard_negative_shapes` | pass |

**Honest reading:** these prove the two failure modes the audit flagged are *avoided* —
the contrastive objective is non-inert, and fusion conditions only invariant features so
it cannot break the coordinate net's equivariance. They do **not** show that multimodal
conditioning improves generation; that needs scale and is explicitly deferred to GPU.

---

## C5 — Integration, multi-objective (BG9), scoped items (BG8), docs (BG12)

- **Integration:** the proven pocket-only graph-first path remains the default end-to-end
  route. Multimodal conditioning (C4) is an opt-in that smoke-trains on CPU.
- **BG9 multi-objective:** implemented via the independent `dti_eval` ranking
  (`rank.compose_and_rank`) — cheap, real, reuses existing code.
- **BG8 momentum distillation:** **scoped, not built.** It needs convergence to show
  value (master §8: keep only if an ablation justifies it); building it speculatively on
  CPU would be fabricated value. Documented with the acceptance test it would need.
- **Docs:** this report; per-group run JSONs under `docs/experiments/`; roadmap/README/
  handoff updates.

---

## Governing honesty line (restated)

Outputs are **hypotheses, not drugs**. The docking proxy is used only if `validate_proxy`
passes, and a match/proxy score is never reported as affinity. The `dti_eval` evaluator
imports nothing from the generator (independence preserved). Baselines M5/M6/M11 and the
`GraphGenerator` ETKDG default path are unchanged. Every small-scale result here is
labelled "not a convergence run"; the convergence runs are the user's to do on GPU with
the Tier 2/3 data, and each group ships with the GPU command to scale it.
