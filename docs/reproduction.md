# Reproduction Guide

Everything here runs on **CPU**. GPU changes speed and feasible scale only, never
whether a feature exists. Downloaded PDB/SDF files are untrusted data: keep them
in their own directory, pass paths as arguments, and run scripts with `python -I`.

## 1. Environment

```bash
python -m pip install -e ".[ml-cpu]"
```

Pulls the CPU stack: numpy, torch (CPU), rdkit, transformers, scipy. Python 3.13.
Verify:

```bash
python -I scripts/show_env.py
python -I -m pytest -q          # full suite: 186 passed
```

For GPU machines, see [`gpu-setup.md`](gpu-setup.md): the CUDA torch install, the
preflight check (`scripts/gpu_preflight.py`), and the GPU smoke tests.

## 2. Zero-data demo (start here)

Runs the entire generate→evaluate stack on synthetic pockets in seconds — no
download, no network:

```bash
python -I scripts/demo.py
```

You will see a tiny generator train, candidates get generated/decoded/evaluated/
ranked, and the evaluator rank real reference molecules (aspirin > caffeine >
a PAINS-flagged quinone > an invalid SMILES). On synthetic pockets the docking
proxy fails its validation gate and is correctly excluded from ranking — the
"validate before ranking" rule in action. This demo is plumbing-only and makes
no scientific claim.

## 3. Data

Two independent tracks; each milestone driver consumes a directory you provide,
so **scale is a data question, not a code one**.

### Prediction track (M1–M3) — DrugBAN "Human" benchmark
A DTI CSV with SMILES / protein-sequence / binary-label columns. Place it at
`data/raw/human.csv`. ESM-2 weights download from Hugging Face on first use; this
environment needs `HF_HUB_DISABLE_XET=1` (the classic download path; the Xet CDN
host is blocked). The code sets this automatically.

### Structural track (M4–M9) — RCSB complexes
Six protein–ligand complexes are used as a worked example. Fetch the PDBs and
extract each ligand to SDF (host `files.rcsb.org`; allow it in the environment
network policy if blocked). Ligand map:

```
1IEP:STI  3PBL:ETQ  4DKL:BF0  2RH1:CAU  1STP:BTN  3ERT:OHT
```

Put the six `*.pdb` in `<pdb-dir>/` and the six `<RESNAME>.sdf` in
`<pdb-dir>/ligsdf/`. This is a **6-complex memorization regime** — enough to
validate the pipeline and measure the conditioning effect, far too little to
train a usable generator. Corpus-scale data (PDBbind / CrossDocked, thousands of
pockets) is gated on blocked hosts, not on this code.

## 4. Running each milestone

Prediction:

```bash
python -I scripts/run_m1.py --input data/raw/human.csv --name human --cross-domain
python -I scripts/run_m2.py --help      # baseline reproduction + PSS
python -I scripts/run_m3_ablation.py --help   # ESM/ITC/cross-attn/ITM/calibration
python -I scripts/audit_reference_splits.py    # leakage re-audit
```

Structural (set `PDB=<pdb-dir>` and `LIG=1IEP:STI,3PBL:ETQ,4DKL:BF0,2RH1:CAU,1STP:BTN,3ERT:OHT`):

```bash
python -I scripts/run_m4.py --pdb-dir $PDB --ligands $LIG --ligand-sdf-dir $PDB/ligsdf
python -I scripts/run_m5.py --pdb-dir $PDB --ligands $LIG --ligand-sdf-dir $PDB/ligsdf --epochs 300
python -I scripts/run_m6.py --pdb-dir $PDB --ligands $LIG --ligand-sdf-dir $PDB/ligsdf --epochs 300
python -I scripts/run_m7.py --pdb-dir $PDB --ligands $LIG --ligand-sdf-dir $PDB/ligsdf
python -I scripts/run_m8.py --pdb-dir $PDB --ligands $LIG --ligand-sdf-dir $PDB/ligsdf --method flow --epochs 300
python -I scripts/run_m9.py --pdb-dir $PDB --ligands $LIG --ligand-sdf-dir $PDB/ligsdf --method flow
```

Each writes a JSON (and M8 a Markdown) artifact under
`docs/experiments/m*-runs/`. Expected headline results are summarized in the
matching `docs/experiments/m*-report.md` and in `docs/evidence-ledger.md`.

## 4b. Graph-first generation + BLIP-Gen (M11–M12, BG-gate, C1–C5)

These use a cached bond-annotated RCSB dataset (`data/m12/cache.pkl`, built by
`scripts/fetch_complexes.py` + the dataset builder; 76 complexes, scaffold-cold split,
leakage-audited). All CPU, `--device auto`, small-scale — **not convergence runs**.

```bash
# connectivity gate: graph-first de-novo connected rate (the 0/102 → 102/102 result)
python -I scripts/run_bg_gate.py --cache data/m12/cache.pkl --epochs 300 \
    --out docs/experiments/bg-gate-runs/run-cpu-300.json --ckpt data/bg-gate/graphgen-cpu-300.pt
python -I scripts/analyze_bg_gate.py --ckpt data/bg-gate/graphgen-cpu-300.pt --cache data/m12/cache.pkl

# C1 learned 3D placement vs the ETKDG baseline (honest negative at this scale)
python -I scripts/run_graph3d.py --device auto --epochs 400 \
    --out docs/experiments/graph3d-runs/run-cpu-400.json --ckpt data/graph3d/placer-cpu-400.pt

# C2 strain constraint: exotic-rate before/after (36.3% → 0%)
python -I scripts/run_strain_eval.py --ckpt data/bg-gate/graphgen-cpu-300.pt \
    --cache data/m12/cache.pkl --out docs/experiments/bg-gate-runs/strain-cpu.json

# C3 head-to-head benchmark (graph-first, strain-constrained, coordinate-diffusion)
python -I scripts/run_blipgen_benchmark.py --device auto --graph-epochs 300 --diff-epochs 400 \
    --samples 6 --out docs/experiments/blipgen-benchmark-runs/run-cpu.json
```

C4/C5 (multimodal conditioning + integration) are correctness-tested, not run-driven —
their value is GPU-gated. Verify the properties directly:

```bash
python -I -m pytest -q tests/test_graph3d.py tests/test_stereo_strain.py \
    tests/test_benchmark.py tests/test_blipgen.py tests/test_integration_c5.py
```

The full C1–C5 write-up with the honesty labels is `docs/experiments/blipgen-report.md`.
GPU scale-up commands (larger data, longer schedules, training the multimodal
conditioner) are in `docs/bg-gate-handoff.md`.

## 5. What to read to assess the project

- `docs/REPORT.md` — the research report (methods, results, limitations).
- `docs/evidence-ledger.md` — every claim → its test/run/report.
- `docs/experiments/m{1..9}-report.md` — per-milestone analysis.
- `docs/model-cards.md` — model cards for the three subsystems.
- `docs/datasets/datasheet.md` — the data actually used, with splits.

## 6. Determinism

All drivers take `--seed` (default fixed). Generation is high-variance across
seeds (M9: mean docking std 1.68); sample many candidates and rank rather than
trusting one. Reports embed provenance (git commit, package versions, seed,
config) via `esp_dti.pipeline.Provenance`.
