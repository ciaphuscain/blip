# BG0 — ESP-DTI-BLIP-Gen Transition Audit & Architecture Specification

**Status:** BG0 (audit + design only). No BG1+ implementation has been written.
This document is the evidence gate; the next milestone (BG-gate / BG1) begins only
after it is approved.

**Scope:** transform the current EGNN-based, pocket-conditioned diffusion/flow
generator (**ESP-DTI-Gen**) into a BLIP-inspired *multimodal* protein-conditioned
molecular generator (**ESP-DTI-BLIP-Gen**), reusing what is proven, keeping the old
generator as a baseline, and never fabricating results.

---

## 1. Why — the honest technical motivation

This is not a rename and not "BLIP because BLIP is fashionable." The current
generator has one decisive, measured failure: it **diffuses 3D coordinates and then
reads bonds off a point cloud, and that cloud is diffuse, not connected.**

| regime | round-trip (decode ground truth) | de-novo connected |
|---|---|---|
| M11, n=6 train, in-set | 6/6 sanitize + constitution match | **0 / 48** |
| M12, n=52 train, **scaffold-cold held-out** | **17/17 sanitize + match** | **0 / 102** |

Two facts follow, both evidenced in `docs/experiments/m11-report.md §4` and
`docs/experiments/m12-report.md`:

1. The **representation and decoder are correct** — they round-trip *unseen*
   scaffold-cold drug molecules losslessly (17/17 sanitize **and** constitutional
   match). The chemistry layer is not the problem.
2. **De-novo generation fragments**, and scaling the training set 6 → 52 complexes
   did not change that (still 0 connected). The connectivity-vs-change cliff is
   intrinsic: samples are connected only when they are near-copies of a training
   molecule (type-change ≈ 0); any real novelty fragments.

The most likely cause is **architectural**: a coordinate-diffusion model places atoms
as an unstructured cloud, and no decoder recovers a molecule from a cloud. The
principled fix is the master prompt's own pivot (§5.3, §6): **generate the molecular
graph first** — connected and valence-valid *by construction* — **then condition 3D
geometry on that graph.** BLIP-style multimodal representation learning supplies the
protein conditioning for that graph decoder. BG0 therefore centers the new
architecture on graph-first generation and **gates the large multimodal investment on
first proving that graph-first generation yields connected molecules** (the BG-gate,
§11).

---

## 2. Current architecture assessment

### 2.1 ESP-DTI-Gen (generator, M5–M12) — what exists

- `dti_gen/egnn.py` — E(3)-equivariant EGNN. Coordinates are updated equivariantly;
  node features are updated with **invariant** messages (pairwise squared distance).
  Consequence: **reflection-invariant → blind to chirality** (cannot distinguish
  enantiomers; tested in M6/M11). This is standard for distance-only E(3) nets and a
  real drug-design limitation.
- `dti_gen/diffusion.py` (DDPM), `flow.py` (rectified flow), `bond_diffusion.py`
  (joint atom+coord+**bond** diffusion, M11). Pocket-conditioned.
- `dti_gen/bonds.py`, `represent.py` — Kekulé bond representation, RDKit
  decode/sanitize, valence-aware + largest-fragment decoder. **Proven lossless**
  (round-trip 17/17 held-out).
- `dti_gen/dataset.py`, `generate.py`, `scripts/{fetch_complexes,train_gen}.py` (M12)
  — RCSB acquisition, cached dataset, **Bemis–Murcko scaffold split + leakage audit**,
  checkpointing, GPU-ready driver (`--device auto`).
- `dti_gen/size_prior.py`, `baselines.py`, `eval_gen.py` — size prior, baselines,
  generation metrics.

**Verdict:** the chemistry, data, device and evaluation scaffolding are solid and
reusable. The *generative core* (coord diffusion → cloud) is the weak link.

### 2.2 ESP-DTI-BLIP (predictor, M2–M3) — what exists, and the inert ITC

- `dti_blip/model.py :: ESPDTIModel` — CLIP-style DTI classifier over precomputed
  `drug||target` features. The critical structural fact (verified in source):

  ```
  combined      = cat(drug, target)          # raw features
  drug_embed    = drug_projector(drug)        # projected/aligned space
  protein_embed = protein_projector(target)
  similarity    = logit_scale * drug_embed @ protein_embed.T   # ← CLIP loss trains THIS
  logits        = classifier(combined)        # ← prediction uses raw features ONLY
  ```

  The CLIP/ITC loss trains `drug_projector`, `protein_projector`, `logit_scale` — a
  space **nothing downstream consumes**. `classifier` never sees the aligned
  embeddings. **M3 measured ITC as inert** (AUROC unchanged): correct, not a tuning
  artifact. BLIP-Gen must route aligned representations into a downstream consumer or
  the contrastive objective is dead again.
- `dti_blip/blip.py :: CrossAttentionInteraction` — attends over **learned slot
  tokens built from pooled vectors**, not real token sequences. M3 found it *hurts*
  AUROC (C4 < C3). The report's own diagnosis: pooled-feature cross-attention has no
  token structure to attend over; **genuine token-level fusion** (ESM residues × atom
  tokens) is the needed fix.
- `dti_blip/blip.py :: ITM` head — BLIP hard-negative matching; M3 found it improves
  **calibration only**, not ranking. Useful but not a generation signal.

**Verdict:** the BLIP *prediction* stack encodes exactly the lessons BLIP-Gen must
not repeat — wire alignment into downstream use, and fuse at the token level.

### 2.3 Independent evaluator (ESP-DTI-Eval, M7–M9)

`dti_eval/` — validity/QED (`chem`), synthetic accessibility (`sa`), PAINS/rules,
docking proxy, independent ranking. Master §13 requires this stay **independent** of
the generator. It does today; BG0 keeps it so.

---

## 3. Proposed ESP-DTI-BLIP-Gen architecture

```
                    ┌──────────────── MULTIMODAL ENCODERS ────────────────┐
 protein sequence ─▶│ ESM-2 (reuse)        → residue tokens  (R, d_esm)   │
 pocket structure ─▶│ ProtStructEncoder NEW → structure tokens (M, d)     │
 ligand graph ─────▶│ MolGraphEncoder   NEW → atom tokens  (N, d)         │
 ligand 3D (opt.)──▶│ GeomEncoder (EGNN+χ)  → geom features (N, d)        │
                    └───────────────────────┬─────────────────────────────┘
                                             ▼
                        FusionTransformer (NEW, token-level, masked)
                        cross-attend residue/structure ↔ atom tokens
                        → fused tokens (R+M+N, d), pooled protein rep z_P
                                             │
        ┌───────────────┬────────────────────┼─────────────────────────────┐
        ▼               ▼                     ▼                             ▼
   PMC (contrastive)  PMM (matching)   MGM decoder (NEW)            Graph-cond 3D
   align z_P,z_M,     fused→match      z_P → autoregressive         (reuse DDPM/flow,
   feeds downstream   logit            atom/bond graph →            conditioned on the
                                       RDKit mol (connected,         GENERATED graph)
                                       valence-valid)                → coords for the
                                                                      SAME molecule
                                             │
                                             ▼
                        ESP-DTI-Eval (independent) + RDKit refinement (MMFF/UFF)
```

Key properties the design must preserve:
- **Graph first, geometry second.** Connectivity is guaranteed by the graph decoder,
  not hoped for from a cloud.
- **Token-level fusion**, not pooled (fixes M3's cross-attention failure).
- **Alignment feeds downstream** (fixes M3's inert ITC).
- **Fusion conditions invariant features only**, so it never breaks the coordinate
  network's E(3) equivariance (master §4.4).
- **Chirality** addressed by parity-sensitive geometry features — and only *claimed*
  where a test demonstrates it (master §4.3).

---

## 4. Component reuse map

| component | decision | note |
|---|---|---|
| `common/device.py` | **reuse** | CPU/CUDA/MPS resolver; all new modules go through it |
| `protein/esm_embed.py` | **reuse + extend** | already extracts residue embeddings; stop mean-pooling, expose residue tokens |
| `protein/similarity.py`, `molecular/fingerprints.py` | **reuse** | homology + scaffold clustering for cold splits |
| `structural/*` | **reuse** | PDB parse, pocket extraction, prep, splits + leakage audit |
| `dti_gen/egnn.py` | **reuse + extend** | add parity-sensitive features for chirality |
| `dti_gen/diffusion.py`, `flow.py` | **reuse + re-condition** | condition on the generated graph, not just pocket |
| `dti_gen/bond_diffusion.py` | **keep as baseline** | M11/M12 joint diffusion stays for comparison |
| `dti_gen/bonds.py`, `represent.py` | **reuse** | lossless decode/sanitize is the chemistry backend for MGM |
| `dti_gen/dataset.py`, `scripts/*` (M12) | **reuse + extend** | add Tier-2/3 loaders behind the same interface |
| `dti_eval/*` | **reuse, keep independent** | expand metrics (BG10), never fuse into the generator |
| `dti_blip/model.py` ITC | **replace** | route alignment downstream (PMC) |
| `dti_blip/blip.py` cross-attn | **replace** | token-level fusion |
| `dti_blip/blip.py` ITM | **adapt** | becomes PMM over token fusion |
| **MGM decoder, FusionTransformer, MolGraphEncoder, ProtStructEncoder** | **new** | §5 |

**Baselines preserved (master §2.2):** EGNN-DDPM (M5), EGNN-flow (M6), joint
bond-diffusion (M11/M12) remain runnable and are the comparison set for BG10.

---

## 5. New-module specifications

Shapes: `R` protein residues, `M` pocket atoms, `N` ligand atoms, `E` bonds,
`d` model width, `B` batch. All modules: CPU-first, `resolve_device`, masked for
variable sizes, seeded for reproducibility.

### 5.1 MolGraphEncoder (new)
- **Input → output:** atom features `(B,N,F_a)` + bond features `(B,E,F_b)` + adjacency
  → atom tokens `(B,N,d)`, graph embedding `(B,d)`.
- **Features (RDKit):** atomic number, formal charge, aromaticity, hybridization,
  valence, H-count, chirality tag, ring membership; bond order, aromatic, ring,
  stereo.
- **Objective:** representation, trained via PMC/PMM/MGM (not standalone).
- **Compute:** small GNN/graph-transformer; CPU-feasible at the sizes here.
- **Failure modes:** over-smoothing (collapse to one vector); ignoring stereo tags.
- **Acceptance:** shape test; **permutation-equivariance** of atom tokens;
  **chirality-sensitivity** (R vs S embeddings differ).

### 5.2 ProtStructEncoder (new)
- **Input → output:** pocket atoms `(B,M,3)` + element/residue types → structure
  tokens `(B,M,d)`.
- **Objective:** geometric pocket representation complementary to ESM sequence.
- **Failure modes:** losing E(3) equivariance; swamping on large pockets (cap/mask).
- **Acceptance:** **E(3) equivariance** test (rotation/translation); masking test.

### 5.3 FusionTransformer (new) — the central change
- **Input → output:** residue tokens `(B,R,d)` + structure tokens `(B,M,d)` + atom
  tokens `(B,N,d)` → fused tokens `(B,R+M+N,d)` + pooled protein rep `z_P (B,d)`.
- **Objective:** token-level cross-modal alignment + fusion (residue↔atom,
  pocket↔fragment).
- **Compute:** attention is `O((R+M+N)^2)`; cap R/M, chunk if needed.
- **Failure modes:** **breaking coordinate-net equivariance** (master §4.4);
  attention collapse; leakage via unmasked pad tokens.
- **Acceptance:** masking correctness; **"fusion touches only invariant features, the
  coordinate branch stays E(3)-equivariant"** test; an ablation showing fusion changes
  a downstream metric (else it is inert like M3).

### 5.4 PMC head — Protein-Molecule Contrastive (new, non-inert)
- **Input → output:** pooled protein `z_P (B,d)`, pooled molecule `z_M (B,d)` →
  symmetric InfoNCE loss, temperature-scaled, in-batch + hard negatives.
- **Non-inertness requirement:** the aligned `z_P`/`z_M` **must feed a downstream
  consumer** (MGM conditioning and/or PMM), unlike M3's ITC.
- **Failure modes:** inert (M3); trivial alignment from leakage.
- **Acceptance:** **ablation — removing PMC changes a downstream generation/matching
  metric** (the test M3's ITC would have failed); leakage-safe negative sampling test.

### 5.5 PMM head — Protein-Molecule Matching (adapt M3 ITM)
- **Input → output:** fused tokens → match logit `(B,)`.
- **Objective:** distinguish compatible vs. incompatible pocket–ligand pairs with
  hard negatives.
- **Hard limit (master §5.2):** the logit is **not** a binding affinity and is never
  reported as one.
- **Acceptance:** calibration (ECE) on a cold split; hard-negative construction is
  leakage-safe.

### 5.6 MGM decoder — Molecular Graph Modelling (new) — *the connectivity fix*
- **Input → output:** fused protein rep `z_P` → autoregressive sequence of
  atom/bond/charge/aromatic/ring/stop tokens → RDKit mol.
- **Guarantees by construction:** connectivity (bonds join the growing graph),
  valence validity (masked illegal actions), variable size (stop token).
- **Failure modes (master §5.3):** invalid partial states; **silently dropping invalid
  outputs** — forbidden; failures are logged by category.
- **Acceptance:** generated-graph **validity + connectivity rate** on held-out
  pockets; **"invalid generations are recorded, not discarded"** test; teacher-forcing
  reconstruction of held-out ligands.

### 5.7 Graph-conditioned 3D (re-condition DDPM/flow)
- **Input → output:** generated graph (atoms+bonds) + pocket → coords `(B,N,3)` for the
  **same** molecule.
- **Objective:** place the generated graph in 3D in the pocket; compare diffusion vs
  flow on identical splits (master §6).
- **Failure modes:** coords inconsistent with the graph (master §6 explicitly forbids
  "generate coords then connect nearby atoms").
- **Acceptance:** **graph↔coord correspondence** (decoded-from-coords graph == input
  graph); clash/geometry sanity vs. the pocket.

---

## 6. Dataset gap analysis (all three tiers approved)

| tier | sources | role | status | leakage control |
|---|---|---|---|---|
| 1 | **RCSB** (M12 fetcher) | structural complexes w/ bond-annotated ligands | **have it**, usable from sandbox, scalable to hundreds | scaffold split + audit (built) |
| 2 | **PDBbind, CrossDocked2020** | larger structural-complex sets | user provides access/files; add loaders behind `GenExample` | homology (protein) + scaffold (ligand) cold splits |
| 3 | **ChEMBL, ZINC** (+ BindingDB) | chemical/bioactivity corpora to **pretrain MolGraphEncoder/MGM**; affinity annotations | user confirms access; streaming/cached loaders | dedup vs. test; BindingDB affinity never treated as truth about generated mols |

- **Roles kept separate** (master §12): complexes ≠ affinity ≠ chemical corpus.
- The build does **not block** on Tier 2/3 — Tier 1 is sufficient to reach and pass the
  connectivity gate; Tier 3 accelerates MGM pretraining once reachable.
- Never select on test; every split audited each run.

---

## 7. Dependency analysis

- **Already present:** torch (cu-enabled build), RDKit, numpy, HuggingFace
  transformers (ESM-2), ruff/pytest. No new mandatory dependency to reach the gate.
- **Possible additions (opt-in, CPU-wheel-checked first):** a graph-NN helper
  (e.g. PyG) — only if a hand-written message-passing layer proves insufficient;
  default is to extend the existing EGNN/attention code to avoid a heavy dep
  (master §16.11). Any addition must have a CPU wheel and not be CUDA-only.
- **Network:** ESM-2 weights load from HuggingFace (fair-esm host is proxy-blocked —
  documented in `esm_embed.py`); RCSB endpoints reachable (verified in M12).

---

## 8. CPU/GPU compatibility plan (GPU available to the user)

- **Mandatory (master §2.1):** CPU-first, GPU-optional, identical functionality, no
  CUDA-only ops, reproducible CPU runs. All new modules route through `resolve_device`
  and ship CPU unit tests; `Generator.save/load` already persists runs.
- **Division of labour:** convergence runs (ESM fine-tune, MGM pretraining, hundreds of
  complexes) target the **user's GPU**; this CPU container validates **plumbing +
  small-scale** evidence, every such number labelled "not a convergence run" (M11/M12
  bar). Each milestone ships a CPU smoke command **and** the matching GPU command.

---

## 9. Testing strategy

- **Per module:** shape, mask, equivariance/invariance, chirality-sensitivity,
  non-inertness ablations (§5).
- **Per milestone:** a CPU-only integration test; a GPU test when hardware is present;
  a leakage audit on every split; a "failures logged, not dropped" test for MGM.
- **Regression:** the current 144-test suite stays green; new tests gate each
  milestone and nothing is marked done because code merely runs (master §14).

---

## 10. Dependency on empirical / literature questions

These need a small experiment or a short literature check **before** committing their
milestone's design (flagged so we don't build on an assumption):

1. **Does graph-first generation actually produce connected molecules here?** → the
   BG-gate experiment (decisive; §11).
2. **Autoregressive vs. one-shot graph generation** (G-SchNet/GraphAF/MiDi-style) under
   CPU-first constraints — pick by a small comparison, not by fashion.
3. **Where to inject chirality** (signed volumes in messages vs. a local frame) — small
   ablation on the enantiomer test.
4. **Does PMC help generation** at all, or is contrastive alignment inert for a
   *generative* decoder too — ablation at BG3, honest either way.
5. **Momentum distillation** (master §9) — experimental; retained only if an ablation
   shows measurable value.

---

## 11. Milestone plan (connectivity gate front-loaded — user-approved)

| milestone | objective | evidence gate |
|---|---|---|
| **BG0** | this audit + spec | approved, no BG1 code written |
| **BG-gate** | MGM core + graph-conditioned 3D, **pocket-only (no BLIP yet)** | **de-novo `connected_rate` on scaffold-cold held-out rises above ~0**; else re-scope |
| BG1 | unified protein(seq+struct) / mol-graph / 3D representations | encoders pass shape+equivariance+chirality tests |
| BG2 | token-level FusionTransformer | fusion changes a downstream metric; coord branch stays equivariant |
| BG3 | PMC (non-inert) | ablation: removing PMC moves a downstream metric |
| BG4 | PMM | calibrated, leakage-safe negatives |
| BG5 | full MGM (modes incl. de novo) | validity+connectivity+novelty on held-out; failures logged |
| BG6 | graph-conditioned diffusion vs flow | identical-split comparison; graph↔coord correspondence |
| BG7 | chemistry + stereochemistry | chirality demonstrated by test, not asserted |
| BG8 | momentum distillation (experimental) | kept only if ablation shows value |
| BG9 | multi-objective + RDKit refinement | Pareto reported, pre/post-refinement recorded |
| BG10 | independent benchmarking vs kept baselines | blind eval; invalid candidates retained |
| BG11 | generalization + ablations | unseen targets/families/scaffolds |
| BG12 | integration + reproducibility | end-to-end reproducible; evidence ledger updated |

Each milestone: requirements → architecture → implementation → unit + integration
tests → scientific validation → performance → evidence report → acceptance (master §2.4).

---

## 12. Risk register

| # | risk | mitigation |
|---|---|---|
| 1 | **Connectivity is architectural, not data** (0 connected at n=52) | BG-gate resolves it before heavy spend |
| 2 | CPU-only here caps evidence | plumbing + small-scale; "not a convergence run" labels; GPU commands shipped |
| 3 | PMC inert like M3's ITC | acceptance ablation that removing PMC moves a downstream metric |
| 4 | Fusion breaks coordinate equivariance (§4.4) | fuse invariant features only; equivariance test gates BG2 |
| 5 | 13-milestone scope | staged, gated, baselines preserved, nothing irreversible, negatives allowed |
| 6 | Dataset access (PDBbind/CrossDocked/ChEMBL licensing) | rely on Tier-1 RCSB we control; Tiers 2–3 opt-in after access check |
| 7 | Overclaiming (affinity from docking, efficacy from drug-likeness) | barred by master §2.3; evaluator independent; outputs are hypotheses |
| 8 | Chirality claimed without proof | claim only where the enantiomer test passes |
| 9 | Heavy new dependency (CUDA-only) | CPU-wheel check first; prefer extending existing code |

---

## 13. BG0 acceptance criteria & what happens next

**BG0 is complete when** this document (a) assesses the current architecture against
the real code paths, (b) specifies the proposed architecture with per-module I/O,
objectives, failure modes and acceptance tests, (c) maps reuse/modify/new, (d)
analyses datasets, dependencies, CPU/GPU and testing, (e) gives a gated milestone plan
and risk register, and (f) states the honest connectivity status
(**round-trip 17/17 held-out, de-novo 0/102 connected**) — all of which it does.

**Next:** on approval, begin the **BG-gate** — build the minimal graph-first generator
(MGM core + graph-conditioned 3D, pocket-only) and measure de-novo connectivity on the
scaffold-cold held-out split. If it does not clear ~0, we re-scope before any
multimodal BLIP investment. **No BG1+ code is written until BG0 is approved.**
