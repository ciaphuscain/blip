# Next-Phase Plan: Stronger Prediction, Usable Generation

This is the forward plan for taking ESP-DTI past the M0–M10 research baseline
toward (a) a prediction model that is measurably strong and (b) generation that
is actually usable. It assumes the two gated resources are now available: **GPUs**
and **corpus-scale data**.

**Honest framing.** Prediction and generation are two separate projects, each
with its own success test. A stronger prediction model is achievable with known
methods. "Good" generation is a research-level effort — more data and compute fix
the *scale* problem, but several blockers are **design** problems that scale alone
will not solve (bond orders, stereochemistry, synthesizability, a trustworthy
scorer). Every phase below has a go/no-go gate; a negative result is a valid
outcome and is reported, not hidden.

---

## A. Prediction — target a strong, leak-free model

**Success test.** Beat the strongest *simple* baseline on cold-split test sets,
across several seeds, with the gap larger than the seed-to-seed spread.

1. **Set baselines first.** Logistic regression / gradient-boosted model on
   fingerprints + a protein k-mer or ESM embedding. Published DTI models often
   barely beat this once leakage is removed, so this number must exist before any
   gain is trusted.
2. **Stronger pretrained encoders.** Larger protein LM (ESM-2 650M+) and a
   pretrained molecular encoder (Chemprop-style MPNN or a pretrained chemical LM).
   Fine-tune the top layers first, not the whole stack.
3. **Simplify the objective.** M3 showed the contrastive term is inert here —
   drop it unless a fresh ablation revives it. Spend effort on the classifier and
   on negative handling (a protein binds many drugs → naive negatives include
   false negatives; use duplicate-aware batching).
4. **Evaluate properly.** AUROC + AUPRC on cluster-cold splits, plus a truly
   external test set; check calibration; keep the leakage audit a hard gate.
5. **Go / no-go.** If the model does not beat the baseline on cold splits, stop
   adding components and report the negative.

---

## B. Generation — change the representation, then scale

> **Update (BG-gate):** step 1 below — "fix the representation first" — has been
> done and validated. The autoregressive, connected-by-construction graph generator
> (`src/esp_dti/dti_gen/graph_gen.py`) lifts de-novo connectivity from **0/102 to
> 102/102** on a scaffold-cold held-out split. Steps 2–5 (stereochemistry, real
> corpus, proper measurement, trusted-evaluator training) are the remaining,
> resource-gated work. See [`bg-gate-handoff.md`](bg-gate-handoff.md) for the proven
> results, the design problems scale will not fix, and the GPU scale-up commands.

**Success test.** Generated molecules are chemically valid, drug-like, and
diverse, and they fit the pocket better than published baselines on the *same*
protocol.

1. **Fix the representation first (the biggest blocker).** The single-bond
   decoder must go. Two good options:
   - **Joint atom + bond diffusion** (EDM / DiffSBDD-style): bond types diffuse
     alongside atom types and coordinates. *Preferred first move* — fits the
     existing diffusion code.
   - **Autoregressive, fragment-based** (Pocket2Mol-style): builds molecules
     piece by piece, more chemically constrained by construction.
2. **Add stereochemistry.** Chirality-aware invariant features (signed volumes)
   so the model distinguishes mirror images. Guard it with a test that *fails* on
   the current reflection-invariant network.
3. **Train on a real corpus.** CrossDocked2020 (~100k pairs) with cluster-based
   splits so test pockets are dissimilar from training pockets.
4. **Measure properly.** Validity (RDKit **and** PoseBusters), uniqueness,
   novelty, diversity, QED, synthetic accessibility, and docking from a **real**
   engine. Benchmark against published models on the identical protocol — never
   compare numbers lifted from different papers.
5. **Use the evaluator to guide training only after it is trusted.** Docking as a
   reward invites reward-hacking; keep the evaluator independent until it has been
   validated against experimental affinities.

---

## C. Order of work

- **Weeks 1–2:** prediction baselines + leakage audit on the larger data; decide
  whether the prediction model is worth pursuing.
- **Weeks 3–6:** switch generation to joint atom–bond diffusion; add stereo
  tests; train on CrossDocked.
- **Weeks 7–10:** full generation benchmark + real docking + PoseBusters.
- **Ongoing:** scale (model/data) only after a smaller run shows the gain holds.

Durations assume a small team with 1–2 GPUs; they are rough and grow quickly with
dataset and model size.

---

## D. Risks to plan for

- Prediction gains are often small; some published results do not survive a clean
  split. Be ready to report that.
- Benchmark-strong generators often produce molecules that are hard to synthesize
  or fail PoseBusters. Track those metrics from the start.
- Docking scores do not reliably predict binding — treat them as a filter, not a
  verdict; validate against measured affinities before ranking by them.

---

## E. What stays from M0–M10

The foundations carry forward unchanged and are the reason this plan is tractable:
leakage-controlled splits + auditor (M1), CPU/GPU-portable code, the independent
evaluator with a validation gate (M7), the generate→evaluate pipeline with
provenance (M8), and the claim→evidence discipline (`evidence-ledger.md`). The
go/no-go gates above are the same evidence-first method applied to the next phase.
