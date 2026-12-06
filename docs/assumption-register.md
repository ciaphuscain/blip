# Assumption Register

Living record of assumptions, their status, and what would falsify or change
them. Update whenever an assumption is confirmed, revised or rejected.

| ID | Assumption | Status | Basis / how to validate | Falsifier |
|---|---|---|---|---|
| A-01 | Scope is small molecules + single protein targets | Active | Project spec Part I.2 | User expands scope with justification |
| A-02 | Unobserved (drug, protein) pairs are **unlabeled**, not confirmed negatives | Active | PU-learning literature; avoids false negatives | Dataset provides measured inactives/decoys |
| A-03 | Primary BLIP task is binary classification; affinity regression where data allows | Active | Reference paper is classification; matches benchmarks | Affinity data turns out central to the goal |
| A-04 | The reference "ESP-DTI" is Wu et al., AAAI-26 (ESM-2 + CLIP + PSS curriculum) | **Confirmed** | PDF provided by user; code at github.com/qianwindfeng/ESP-DTI | — |
| A-05 | Reproduction centers the **cold/cross-domain** protocol; in-domain AUC≈0.99 reflects redundancy, not skill | Active | Known Human/C.elegans/BindingDB inflation; paper's own cross-domain tables | Cold-split numbers also implausibly high after leakage audit |
| A-06 | λ_clip, λ_contrast, α schedule step, proj_dim are **not specified** in the paper and must be swept | **Confirmed** | Read of paper; values absent | Authors' code pins them (check on M2 repo review) |
| A-07 | Frozen ESM-2 + on-disk embedding cache makes CPU dev viable | Active | Embeddings computed once; matches paper's frozen default | Cache size/time infeasible within 61 GB / this CPU |
| A-08 | This cloud session is CPU-only; GPU-scale training happens on user hardware | **Confirmed** | `nvidia-smi` absent; 4 vCPU, 15 GiB RAM measured | User attaches a GPU environment |
| A-09 | Prediction and generation datasets stay separate (distinct objectives) | Active | Project spec Part IV | — |
| A-10 | 3D generation full training is GPU-class; CPU path is correctness + reduced-scale only | Active | SBDD literature compute profiles | Profiling shows CPU feasible at useful scale |
| A-11 | Docking (Vina) must be protocol-validated (redocking RMSD, actives/decoys) before it ranks candidates | Active | PoseCheck/PoseBusters findings | — |
| A-12 | Evaluator must be independent of generator; no Eval→Gen training loop until Eval reliability is shown | Active | Reward-hacking risk (spec Part VIII) | Established reliability justifies a guarded loop |
| A-13 | src-layout package `esp_dti` is preferred over bare `src/<area>` dirs | **Confirmed** | ADR-0002; installable/testable | — |
| A-14 | Core stays torch-free so a fresh CPU env installs/runs the foundation | **Confirmed** | ADR-0003; 20 tests green w/o torch | — |

## Open questions (tracked, not blocking M0)

- Q-01 Which negative-sampling / PU scheme best matches each dataset's label
  semantics? (M1)
- Q-02 Does BLIP cross-attention + ITM beat contrastive-only under cold splits?
  (M3 ablation)
- Q-03 Does ESP-DTI-Gen genuinely condition on the pocket? (M6 shuffled-pocket
  test)
- Q-04 Is docking discriminative on our targets? (M7 protocol validation)
