# Development Roadmap

Incremental cycle: **Investigate → Specify → Design → Implement → Test →
Measure → Diagnose → Improve → Document → Reassess.** Each milestone exits on an
*evidence* gate, not "code runs."

| Milestone | Deliverable | Exit criterion | Depends on |
|---|---|---|---|
| **M0** ✅ | Spec, literature review, assumption register, repo skeleton, device mgmt, configs, ADRs, compute feasibility | Scope + foundational assumptions clear; CPU suite green | — |
| **M1** ✅ | Prediction data pipeline, molecular + protein standardization, label-quality report, **leakage audit**, frozen manifests, all split definitions | Data + evaluation partitions reproducible & leakage-audited (validated on DrugBAN Human; 2 certified-clean cold protocols) | M0 |
| **M2** ✅ | Reproduce ESP-DTI baseline (Wu et al., AAAI-26) incl. PSS curriculum; training config; reproduction comparison; failure analysis | Baseline understood & re-implemented (architecture + loss + PSS); CPU smoke + full `human/{random,cold}` runs; 6 paper-vs-code discrepancies documented; headline-metric reproduction pending ESM run on audited splits (→M3) | M1, reference repo |
| **M3** ✅ | ESP-DTI-BLIP: encoder experiments, contrastive baseline, cross-attention, ITM matching, ablations, cold/cross-domain eval, calibration/uncertainty | Evidence recorded for/against each component on an M1 certified-clean drug-cluster-cold split (3 seeds): ESM encoder helps (+0.03 AUROC); ITC is architecturally inert; curriculum/cross-attn don't help; ITM aids calibration only; plain MLP best for discrimination. Reference splits shown to leak. MC-dropout uncertainty informative. | M2 |
| **M4** ✅ | Structural data ingestion, protein/ligand prep, pocket extraction, quality filtering, leakage-controlled splits | Pipeline (parse→prep→pocket→quality→cluster-cold split→hashed manifest) validated on synthetic fixtures + 6 real RCSB complexes; covalent ligand flagged; leakage audit clean; RDKit-only, CPU. Corpus-scale ingest gated on blocked data hosts, not code. | M1 |
| **M5** ✅ | Molecular representation, pocket encoder, initial generative model, training + sampling, reconstruction, baseline eval | E(3)-equivariant pocket-conditioned diffusion: trains (loss 22→0.5), **equivariance unit-tested**, reconstruction RMSD monotonic in noise (1.15/2.92/4.34 Å), 99.7% pocket containment; de novo samples measurable but 0% RDKit-valid (no valence constraint yet). Memorization regime (6 complexes); corpus-scale gated on blocked data hosts. | M4 |
| **M6** ✅ | Improved conditional generation; diffusion vs flow-matching; equivariance + stereochemistry tests; conditionality + generalization experiments | Validity gap closed (valence-aware decoder 0%→100% connectivity-valid; bond orders not perceived); flow matching reconstructs tighter than DDPM at every noise level (0.64/1.85/3.10 vs 1.19/2.93/4.30 Å) on the same net; **genuine pocket conditioning shown** via noise-fixed pocket-swap counterfactual (self<cross RMSD both methods; correct pocket best 4/6); reflection-invariance (no chirality) documented + unit-tested. Still 6-complex memorization regime; corpus scale gated on blocked hosts. | M5 |
| **M7** ✅ | ESP-DTI-Eval: chemical validation, validated docking protocol, ADMET, synthetic feasibility, optional MD, independent ranking | Independent evaluator (no shared params with Gen): RDKit validity/QED/descriptors, PAINS, Ertl SA, named ADMET rules; docking pose-score proxy **validated before ranking** via native-pose recognition (0/6 for the naive first proxy → 6/6 for the LJ proxy; gate caught the bad one); transparent ranking keeps invalid candidates (never hidden), redistributes docking weight for pose-free candidates. No docking engine here → proxy only, affinity never claimed; limitations documented. | M4 (+M3 signal) |
| **M8** ✅ | Formal interfaces, integrated generate→evaluate workflow, candidate reports, end-to-end tests, provenance | `pipeline.py` wires Gen→Eval behind a `SupportsSample` Protocol; per-pocket candidate reports (JSON+Markdown) with provenance (git/versions/seed/config). End-to-end on 6 complexes: evaluator (blind to origin) ranks native #1 and generated #2–#7, for the right reasons (generated blobs: SA 5.7–8.8, docking 2.1→−1.6 vs native 2.33/7.58). Invalid candidates + decode failures kept and flagged, never dropped (unit-tested). | M3, M6, M7 |
| **M9** ✅ | Baseline comparisons, ablations, generalization, uncertainty, external validation, CPU/GPU perf reports | Claim→evidence ledger (`docs/evidence-ledger.md`) backs every important claim with a test/run/report, negatives included: generator beats a random-cloud null on every axis (docking 0.19 vs −1.61) but is far below native (6.99); LOO generalization inconclusive at n=6 (held-out 2.89 ≈ train 3.06 Å); CPU perf characterized (0.18 s/epoch, 0.87 s/sample); high sampling variance (docking std 1.68). External validation stated as a gated gap. | M8 |
| **M10** ✅ | Research report, diagrams, dataset docs, configs, reproduction guide, model cards, limitations, demo | `docs/REPORT.md` (capstone), `reproduction.md`, `model-cards.md`, `datasets/datasheet.md`, Mermaid architecture + candidate-flow diagrams, self-contained `scripts/demo.py` (synthetic, no download, seconds), README refreshed, M0 `evaluation`/`integration` scaffolds reconciled with built `dti_eval`/`pipeline`. Another researcher can run the demo, follow the guide, and check every claim against the evidence ledger. | M9 |
| **M11** ✅ | Bond-aware generation (joint atom+coord+bond diffusion); real-validity evaluation; shareable online demo | Connectivity is now a **generated variable**: a pairwise bond head on the shared E(3)-equivariant trunk (rotation/translation/reflection-invariant, unit-tested) jointly diffuses a per-pair bond matrix; samples decode via RDKit **sanitization** into real molecules with double/triple/aromatic bonds. Bond representation is **lossless** (6/6 real drugs round-trip to correct constitution, Kekulé storage handles carbazole-type NH rings). Valence-aware decoder lifts sampled validity 0.33→**0.97** (35/36), 58% carry a real multi-bond. Honest negatives: QED 0.24 / SA 6.05 (valid, not good) and native-bond recovery poor (edge 0.45, order 0.25) — capability real, accuracy not there at n=6. **Viability finding (§4): de-novo generation fragments (0/48 samples connected); reconstruction stays connected only at near-copy noise — connectivity and change are mutually exclusive at n=6, so the usable modes are lossless round-trip and low-noise pose denoising, not de-novo design.** Shareable interactive demo (`docs/demo/`) depicts only the round-trip and states the de-novo limit as a number. Still 6-complex memorization regime. | M6, M7 |

## Priority ordering (P0 first)

1. Data quality & leakage control (M1) — **P0**
2. Baseline reproduction (M2) — P0
3. BLIP extension experiments (M3) — P1
4. Structural generation baseline (M4–M5) — P1
5. Independent evaluation (M7) — P1
6. Integration (M8) — P2
7. External validation (M9) — P2

Deferred (not now): MLflow/Optuna infra, multi-GPU, Eval→Gen feedback loop.

## Beyond M10

With GPUs and corpus-scale data available, the forward plan — stronger
leak-free prediction and a redesign toward usable generation (joint atom–bond
modeling, stereochemistry, a validated real docking engine), each with go/no-go
gates — is in [`docs/next-phase-plan.md`](next-phase-plan.md).
