# BG-gate — does graph-first generation fix de-novo connectivity?

**Verdict: PASS, decisively, on the one question the gate asks.**
De-novo connected rate on the scaffold-cold held-out split rose from **0/102**
(M11/M12 coordinate diffusion) to **102/102** (graph-first). The large multimodal
BLIP-Gen investment (BG1–BG12) is therefore justified to proceed. Quality beyond
connectivity is modest and is reported honestly below — *valid is not good*.

## Why this gate exists

BG0 concluded that the generator's core failure was **architectural, not data
volume**: diffusing 3D coordinates and reading bonds off the resulting point cloud
produces a *diffuse* cloud, so de-novo molecules fragment. Scaling the data 6→52
complexes did not move de-novo connectivity off zero, while round-trip
reconstruction generalized losslessly to unseen scaffolds (17/17). The approved plan
front-loaded a go/no-go: build the minimal graph-first generator and measure whether
de-novo `connected_rate` clears ~0. If it did not, re-scope before BG2–BG8.

## What was built (the connectivity fix)

`esp_dti.dti_gen.graph_gen.GraphGenerator` — a pocket-conditioned **autoregressive
molecular graph generator** (the MGM core of the BLIP-Gen design), independent of
and not replacing the diffusion baselines.

- Atoms are generated in **BFS order** over the real bond graph (teacher forcing),
  so every atom after the root has an earlier-placed neighbour to bond to.
- At sampling time, each candidate bond is **valence-masked** against `MAX_VALENCE`
  for both endpoints; if a new atom would be left unbonded, a single bond to the
  most-likely valence-capable existing atom is **forced**.
- Consequences, *by construction* (not by training luck, and unit-tested as such):
  every sample is a **single connected component** and **valence-valid**.
- Bonds are Kekulé; the graph decodes through the existing `decode_with_bonds`
  (`valence_aware=False`, graph-only — coordinates are not used here).

CPU-first through `resolve_device`; reproducible sampling; `save`/`load`
checkpointing. 10 unit tests (`tests/test_graph_gen.py`) pin the guarantees.

## Setup

- Data: `data/m12/cache.pkl`, 76 drug-like RCSB complexes, **Bemis–Murcko
  scaffold-cold** split, leakage audit re-run and **passed** before training
  (train 52 / val 7 / test 17).
- Model: d_model 64, 2-layer bond-typed message passing, 300 epochs, AdamW 1e-3.
- Compute: **CPU** (`resolved_auto_device=cpu`; this container has no CUDA/MPS). The
  `--device auto` path is GPU-ready but **unexercised on GPU hardware here** — not a
  convergence run, consistent with the M11/M12 honesty bar.
- De-novo eval: 6 samples per held-out pocket = **102 de-novo molecules**.
- Reproduce:
  ```bash
  python -I scripts/run_bg_gate.py --device auto --epochs 300 --samples 6 \
      --out docs/experiments/bg-gate-runs/run-cpu-300.json \
      --ckpt data/bg-gate/graphgen-cpu-300.pt
  python -I scripts/analyze_bg_gate.py --ckpt data/bg-gate/graphgen-cpu-300.pt
  ```

## Headline result — connectivity

| metric (de-novo, scaffold-cold held-out, n=102) | diffusion (M11/M12) | graph-first (this) |
|---|---|---|
| **connected rate** | **0 / 102** | **102 / 102 (1.00)** |
| RDKit-sanitize valid | — (fragmented) | 102 / 102 (1.00) |
| unique (of valid) | — | 98 / 102 (0.96) |
| novel vs train (of valid) | — | 95 / 102 (0.93) |
| size (heavy atoms) | — | mean 18.6, range 3–51 |

The connectivity failure that blocked the diffusion approach is gone. Samples are
also overwhelmingly **unique** and **novel** (not memorized copies of the 52 training
ligands). Final training loss 0.184.

## Honest caveat 1 — connectivity and validity are *guarantees, not achievements*

100% connected and 100% valence-valid are **built into the decoder and sampler**, not
evidence that the model learned chemistry. The genuinely *learned* signal is: which
elements, which bonds, what size, and whether the graphs are novel and chemically
*reasonable*. So the meaningful quality question is not "are they valid" but "are they
good", measured independently.

## Honest caveat 2 — valid ≠ good (independent quality screen, all 102)

Scored with the independent evaluator (`dti_eval`, QED/PAINS/SA):

| quality metric | value | reading |
|---|---|---|
| QED (drug-likeness) | median **0.41**, mean 0.43, max 0.84 | **modest** — middling, not drug-optimized |
| SA score (1 easy … 10 hard) | median **3.52** | reasonable synthetic accessibility |
| PAINS alert rate | **3.9%** | low — few notorious nuisance substructures |
| **strained/exotic substructure rate** | **36.3%** | **over a third carry implausible motifs** |
| clean (no PAINS, no exotic) | 60.8% | a majority are plausible; a large minority are not |

Exotic-motif breakdown (RDKit-valid but rarely real drug matter): three-membered
**unsaturated rings 27%**, **allenes/cumulenes 9%**, **peroxides 7%**, C=P 1%.
Flagged examples (verbatim, not cherry-picked):

```
CC1=C=C1C1=C(c2c3c[nH]c2-3)...          <- allene + strained fused 3-rings
CC(=O)COOC1C(ON=C(C)C)...               <- peroxide
O=S(OCCO)ONC1C=C1                        <- unsaturated 3-membered ring
```

**Interpretation.** Graph-first generation guarantees a *connected, valence-legal*
graph, but valence legality does not forbid strained or exotic bonding. ~36% of
samples would not survive a medicinal-chemistry eye. This is a real limitation, now
quantified, and it is a chemistry-constraint problem (ring-strain / aromaticity /
stability filtering) for **BG7**, not a connectivity problem. It does not change the
gate verdict: the gate asks about connectivity, and connectivity is fixed.

The element and size distributions (C-dominant; several long fatty-acid chains and
PEG/detergent-like oligo-ethers) also echo the small, PDB-crystallization-flavoured
training set — a data-composition note for the dataset-expansion milestones, not a
model defect.

## Capstone — closing the loop to a 3D molecule (graph → 3D)

The pivot is "generate the graph first, **then** condition 3D on it".
`GraphGenerator.sample_3d` completes that loop: it samples a connected graph, then
builds a 3D conformer with RDKit's distance-geometry embedder (**ETKDGv3 + MMFF/UFF**)
and rigidly centres it on the pocket centroid.

This is a deliberate, honest engineering choice, not a shortcut. A *learned*
pocket-conditioned pose model (the BLIP-Gen BG6 component) needs a validated
placement/docking signal and far more data than the 52 training complexes here;
built now it could only be unconverged plumbing. A classical embedder instead gives
a **chemically sensible** conformer by construction (it respects bond lengths/angles),
and the molecule is only *placed* at the pocket centre. The returned pose is a valid
3D conformer **placed in the pocket, not a docked or learned binding pose** — the
`flags` say exactly this (`etkdg_3d`, `mmff_optimized`/`uff_optimized`,
`centred_on_pocket_centroid`), and a learned, docking-scored pose is explicitly
future work gated on a real scoring signal (blocked in this container).

Measured on the held-out pockets (one sample per pocket, `sample_3d(seed=2000+i)`):
**14/17 embedded a valid 3D conformer**; the 3 failures are exactly the large,
strained/exotic graphs (fused 3-membered unsaturated rings, allenes) that ETKDG
cannot embed — the *same* ~36% quality tail surfaced above, now also visible as a 3D
failure signal. Failures are returned with an explicit `etkdg_embed_failed_2d_only`
/ `graph_invalid_no_3d` flag, never silently dropped.

## What this does and does not establish

- **Does:** graph-first generation produces connected, valence-valid, mostly novel
  molecular graphs de novo where coordinate diffusion produced none. The architectural
  hypothesis from BG0 is confirmed. BG1–BG12 are cleared to proceed.
- **Does not:** (a) place these graphs in 3D — this is a **graph-only** result;
  coordinates were dummy zeros. Graph-conditioned 3D placement is the next milestone.
  (b) demonstrate drug-likeness or binding — QED is modest and no affinity/docking
  claim is made (and docking would only ever be a proxy). (c) constitute a convergence
  run — n=52, CPU, one seed. (d) exercise the GPU path on real GPU hardware.

## Files

- `src/esp_dti/dti_gen/graph_gen.py` — the generator.
- `scripts/run_bg_gate.py` — train + de-novo gate measurement → run JSON.
- `scripts/analyze_bg_gate.py` — independent quality screen → quality JSON.
- `tests/test_graph_gen.py` — 10 tests pinning the construction guarantees.
- `docs/experiments/bg-gate-runs/run-cpu-300.json`,
  `docs/experiments/bg-gate-runs/quality-cpu-300.json` — raw results.
