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

## Known limitations scale will NOT fix (design problems, carried forward)

The honest quality screen (`scripts/analyze_bg_gate.py`, independent `dti_eval`):
QED median **0.41**, SA **3.5**, PAINS **3.9%**, but **36%** of samples carry
strained/exotic motifs and only **61%** are clean (no PAINS, no exotic).

1. **Strained/exotic chemistry (36%)** — fused 3-membered unsaturated rings, allenes,
   peroxides. RDKit-valid but not real drug matter; also the cause of the 3/17 ETKDG
   3D failures. Needs ring/aromaticity/stability constraints in the decoder → **BG7**.
2. **No learned binding pose** — `sample_3d` *places* a conformer at the pocket
   centroid; it does not dock. A learned, docking-scored pose needs a trustworthy
   scorer (the docking proxy is a proxy, never affinity) → **BG6**, gated.

## Scoped but gated on GPU + larger data (your GPU, not this container)

BG1–BG12 are fully specified in the BG0 audit (per-module I/O, objective, failure
modes, acceptance tests). They are not built here on purpose: at n=52 on CPU they
could only be unconverged plumbing, which the project's honesty rules forbid shipping
as a result. Resume them where the convergence runs live.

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
