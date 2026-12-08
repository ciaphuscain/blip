# BG-gate → BLIP-Gen handoff

One page: what the ESP-DTI-BLIP-Gen effort has **proven**, what is **scoped but
gated** on resources this CPU container does not have, and the **exact commands** to
resume on a GPU. Every number here traces to a committed file under
`docs/experiments/bg-gate-runs/` — nothing is estimated.

## Where the project stands

The BLIP-Gen transition was front-loaded (BG0 → BG-gate) around its single biggest
scientific risk: **was the de-novo connectivity failure fixable, or was coordinate
diffusion simply the wrong architecture?** That question is now answered.

- **BG0** — architecture audit + full BG1–BG12 spec:
  [`architecture/blip_gen_transition_audit.md`](architecture/blip_gen_transition_audit.md).
- **BG-gate** — the connectivity fix, built and measured:
  [`experiments/bg-gate-report.md`](experiments/bg-gate-report.md).

## Proven (committed, tested, reproducible on CPU)

| claim | evidence | source |
|---|---|---|
| Graph-first generation fixes de-novo connectivity | connected **0/102 → 102/102** on scaffold-cold held-out | `bg-gate-runs/run-cpu-300.json` |
| Samples are not memorized | **96%** unique, **93%** novel (of valid) | same |
| The representation already generalizes | round-trip **17/17** sanitize+match on unseen scaffolds (M12) | `experiments/m12-report.md` |
| The 3D loop closes | `sample_3d` embeds **14/17** held-out pockets (ETKDG+MMFF, pocket-centroid placement) | `bg-gate-report.md` §Capstone |

Connected + valence-valid are **construction guarantees** of `graph_gen.py`
(BFS order + valence masking + forced parent-bond), pinned by 11 unit tests in
`tests/test_graph_gen.py` — not training luck.

## Known limitations (status after the C1–C5 build)

The honest quality screen (`scripts/analyze_bg_gate.py`, independent `dti_eval`):
QED median **0.41**, SA **3.5**, PAINS **3.9%**, but **36%** of samples carry
strained/exotic motifs and only **61%** are clean (no PAINS, no exotic).

1. **Strained/exotic chemistry (36%)** — fused 3-membered unsaturated rings, allenes,
   peroxides. RDKit-valid but not real drug matter; also the cause of the 3/17 ETKDG
   3D failures. **Addressed (C2/BG7):** `chem_filters` + opt-in `sample_constrained`
   drive this **36.3% → 0.0%** with coverage preserved (`bg-gate-runs/strain-cpu.json`).
   It is a sampling-time filter, off by default, not a learned prior — a learned
   chemistry prior is still the GPU-scale goal.
2. **No learned binding pose** — `sample_3d` *places* a conformer; it does not dock.
   **Learned placement now exists (C1/BG6):** `graph3d.py` places a fixed graph with a
   pocket-conditioned EGNN. At n=52/CPU it is **not competitive with ETKDG** on geometry
   (RMSD 3.10 vs 2.45 Å; `graph3d-runs/run-cpu-400.json`), so ETKDG stays the default —
   an honest negative, see [`experiments/blipgen-report.md`](experiments/blipgen-report.md).
   A learned, docking-*scored* pose still needs a trustworthy scorer (the docking proxy
   is a proxy, never affinity) and remains gated.

## Built since this handoff (C1–C5) — correctness here, value on GPU

The multimodal stack and the remaining generation pieces are now **built and tested**;
what is CPU-provable is proved, and what needs convergence is labelled as such. See
[`experiments/blipgen-report.md`](experiments/blipgen-report.md) for the full table.

| group | built | evidence class |
|---|---|---|
| C1 (BG6) | learned graph-conditioned 3D placer (`graph3d.py`) | real CPU evidence — ETKDG still wins at this scale (honest negative) |
| C2 (BG7) | parity/stereo feature + strain filter (`stereo.py`, `chem_filters.py`) | real CPU evidence — exotic 36.3% → 0% |
| C3 (BG10/11) | head-to-head benchmark harness (`benchmark.py`) | reproducible metric family |
| C4 (BG1–BG4) | `dti_blipgen/`: encoders, fusion, PMC (non-inert), PMM (no-affinity guard) | correctness-tested (12 acceptance tests); **value GPU-gated** |
| C5 (BG9/BG12) | `BlipGenerator` tie (default unchanged), Pareto ranking (`dti_eval/pareto.py`) | integration + unit-tested |
| BG5, BG8 | **scoped, not built** — full-MGM extensions, momentum distillation | need convergence to justify |

**To train the multimodal conditioning at scale (C4/C5, GPU):** build the enlarged
dataset (below), then train the graph generator and a `MultiModalConditioner`
(`src/esp_dti/dti_blipgen/generator.py`) jointly on `--device auto`, supplying ESM
residue tokens (`esp_dti.protein.esm_embed.esm_residue_embedding`) as `residue_emb`. The
non-inert `extra_cond` hook is already in `GraphGenerator.sample*`; the ablation that
proves value is *multimodal vs pocket-only* on the C3 benchmark at scale.

**To scale the learned 3D placer (C1, GPU):**

```bash
python -I scripts/run_graph3d.py --device auto --epochs 4000 \
    --feat-dim 256 --hidden-dim 256 --n-layers 6 --cache data/big/cache.pkl \
    --out docs/experiments/graph3d-runs/run-gpu.json --ckpt data/graph3d/placer-gpu.pt
```

## Scoped but gated on GPU + larger data (your GPU, not this container)

The remaining BG items' *value* needs GPU + Tier 2/3 data this CPU container lacks:
at n=52 on CPU they can only be unconverged plumbing, which the honesty rules forbid
shipping as a result. Resume them where the convergence runs live.

**Scale-up commands (the drivers are already `--device auto`):**

```bash
# 1. enlarge the structural-complex dataset (Tier 1, RCSB — in repo, no extra access)
python -I scripts/fetch_complexes.py --n 400 \
    --out-dir data/big/raw --manifest data/big/manifest.txt
python -I -c "from esp_dti.dti_gen.dataset import build_dataset; \
    build_dataset('data/big/raw', 'data/big/manifest.txt', 'data/big/cache.pkl')"
```

```bash
# 2. re-run the connectivity gate on GPU at scale
python -I scripts/run_bg_gate.py --device auto --cache data/big/cache.pkl \
    --epochs 2000 --d-model 256 --samples 20 \
    --out docs/experiments/bg-gate-runs/run-gpu.json \
    --ckpt data/bg-gate/graphgen-gpu.pt
python -I scripts/analyze_bg_gate.py --ckpt data/bg-gate/graphgen-gpu.pt \
    --cache data/big/cache.pkl
```

**Tier 2/3 data** (PDBbind/CrossDocked for more complexes; ChEMBL/ZINC to pretrain
the graph encoder; BindingDB for affinity *annotations*, never as truth about
generated molecules): add loaders behind the existing `GenExample` + leakage-audit
interface (`src/esp_dti/dti_gen/dataset.py`) once access exists. Keep the data roles
separate and every split cold + audited, as the BG0 audit specifies.

## What stays intact

Baselines **M5** (EGNN-DDPM), **M6** (EGNN-flow), **M11/M12** (joint bond-diffusion)
are untouched and remain the comparison points for any BLIP-Gen benchmark (BG10).
The graph generator is an independent module, not a replacement.
