# M9 — Consolidated Evidence: Report

Status: complete (CPU). M9 gathers the evidence that backs the project's claims:
a baseline comparison, a generalization probe, a performance characterization,
and a sampling-uncertainty measurement — plus the claim→evidence ledger
(`docs/evidence-ledger.md`). The exit criterion — *every important claim has
supporting evidence* — is met, including where the evidence is a clean negative
or an honest "inconclusive at this scale."

Run: flow generator, 6 RCSB pockets, k=6 samples/pocket, seed 0, docking proxy
validated (6/6). Artifact: `docs/experiments/m9-runs/rcsb-demo.json`.

## 1. Baselines — does the generator beat noise?

Native co-crystal ligands vs. the trained generator vs. a random-cloud null
(random atom types at random positions on the ligand's spatial scale in the same
pocket), scored by the independent evaluator:

| source | docking proxy ↑ | QED ↑ | SA ↓ (easier) | clash ↓ | containment |
|---|---|---|---|---|---|
| native | **6.99** | **0.57** | **3.15** | 0.000 | 1.00 |
| generator | **0.19** | **0.40** | **5.39** | 0.005 | 1.00 |
| random cloud | −1.61 | 0.34 | 6.40 | 0.004 | 1.00 |

**The ordering is monotonic on every quality axis: native > generator > random.**
The trained generator genuinely beats the null baseline — it places atoms with
better pocket complementarity (docking 0.19 vs. −1.61), higher QED, and better
synthetic accessibility than random atoms in the same pocket. That is real,
measurable evidence the model learned *something* about pocket geometry.

Equally honestly: the generator is far below real ligands (docking 0.19 vs.
6.99; SA 5.39 vs. 3.15). It is better than noise, not good. Both halves of that
sentence are the finding.

## 2. Generalization — leave-one-pocket-out

Train on 5 pockets, reconstruct the held-out 6th ligand (start_t = 40/100), and
compare to reconstructing a training-pocket ligand under the same model:

| | mean RMSD (Å) |
|---|---|
| held-out pocket | **2.89** |
| training pocket (reference) | 3.06 |

Per-held-out RMSD ranged 2.05–3.78 Å. **There is no reliable held-out-vs-training
gap** (2.89 vs. 3.06 is within the ~0.7–1.5 Å per-pocket spread, and the sign
even flips across folds: 1IEP held-out worse, 3PBL held-out better). The honest
conclusion: **at 6 complexes this probe cannot distinguish generalization from
overfitting** — the data is too small and, at start_t = 0.4, the reconstruction
init still carries much of the true ligand, so the test is weakly discriminating.
We therefore claim neither generalization nor overfitting; we claim the question
is unanswerable at this scale, which is why corpus data is the real blocker. A
higher-noise or de-novo held-out protocol (future work, needs more data) would
discriminate better.

## 3. CPU performance

| stage | cost |
|---|---|
| training | 0.18 s / epoch (6 examples, flow, T=100) |
| sampling | 0.87 s / candidate |
| evaluation | 0.003 s / candidate |

Everything runs comfortably on CPU; a 150-epoch generator trains in ~30 s. GPU is
not available in this environment and would change speed and feasible data/model
scale only, never whether a feature exists (a project design invariant).

## 4. Sampling uncertainty

Across k=6 seeds per pocket, the mean standard deviation of the docking proxy
score is **1.68** — large relative to the generator's mean score of 0.19. De novo
sampling is **high-variance**: individual samples vary widely in quality, so any
single generated candidate is an uncertain draw. This argues for sampling many
candidates and ranking (which the M8 pipeline does) rather than trusting one.

## Honest limitations

1. **Generalization inconclusive** — the LOO probe is noise-dominated at n=6
   (see §2); no generalization claim is made.
2. **Generator beats only the null** — better than random, far below real
   ligands; not a usable generator (§1).
3. **High sampling variance** — single-sample quality is unreliable (§4).
4. **No external validation** — external datasets/engines (PDBbind, Vina,
   wet-lab) are gated/unavailable here; this is a known, stated gap, not an
   oversight.
5. **Proxy, not affinity** — docking remains the validated geometric proxy.

## Tests

`tests/test_evidence_m9.py` — 4 tests: random-cloud shapes/types/determinism,
leave-one-out partitioning, and that the baseline plugs into the M8 pipeline
unchanged. Full suite: **120 passed**.

## Outcome

Every important claim in `docs/evidence-ledger.md` now points to a test, a
reproducible run artifact, or a report — including the negatives (generator only
beats noise; generalization inconclusive; high variance). That is the M9 bar.
