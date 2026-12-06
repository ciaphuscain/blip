# Literature Review (M0)

Grounding references for ESP-DTI. Peer-reviewed work and preprints are kept
separate. Details verified via web search on 2026-12-06; benchmark numbers not
re-derived here — consult the primary tables before citing figures.

## 0. The reference baseline (M2 target)

**Wu, Q.; Lv, J.; Zhang, Z.; Cui, F. "Generalizable Drug-Target Interaction
Prediction via ESM-2 Representations and Progressive Contrastive Curriculum
Learning."** AAAI-26 (The Fortieth AAAI Conference on Artificial Intelligence),
pp. 1276–1283. Hainan University. Code: https://github.com/qianwindfeng/ESP-DTI

- **Objective:** robust, generalizable DTI prediction under distribution shift
  and label scarcity.
- **Architecture:** ESM-2 protein embeddings (mean-pooled + a self-attention/FFN
  block) + RDKit drug features (Morgan ∥ MACCS ∥ descriptors); CLIP-style
  symmetric InfoNCE alignment with learnable temperature; Progressive Sample
  Selection Strategy (confidence-based hard-first curriculum, α₀=0.90,
  recall when |hard|/|S₀|<0.50); 2-layer MLP classifier. Objective
  `L_cls + λ_clip·L_clip + λ_contrast·L_contrast`.
- **Datasets:** Human & C. elegans (Tsubaki et al. 2018 processing), BindingDB,
  BioSNAP. In-domain (random), cold-start (unseen drugs/proteins), and
  cross-domain (cluster-based, DrugBAN-style) protocols.
- **Headline results:** in-domain AUC/AUPR ≈ 0.94–0.995; **cold/cross-domain**
  AUC ≈ 0.66–0.82 (the meaningful regime). Ablations: removing ESM-2 hurts most,
  then CLIP alignment, then curriculum.
- **Reproduction gaps (ESP-DTI):** λ_clip, λ_contrast, α schedule step, proj_dim
  not stated; "same partitions/preprocessing as MlanDTI datasets" — reproduction
  depends on that pipeline.
- **Scientific caveat:** in-domain ≈0.99 reflects well-documented
  redundancy/easy-negative inflation in these benchmarks; center the cold and
  cross-domain protocols.

## 1. Peer-reviewed — DTI prediction & representations

- **ConPLex** — Singh, Sledzieski, Bryson, Cowen, Berger. *PNAS* 120(24):
  e2220778120 (2023). Contrastive co-embedding of drug + PLM protein features,
  protein-anchored; decoy-resistant. https://pubmed.ncbi.nlm.nih.gov/37289807/
- **DrugBAN** — Bai, Miljković, John, Lu. *Nat. Mach. Intell.* (2023),
  10.1038/s42256-022-00605-1. Bilinear attention over substructures × residues +
  conditional domain-adversarial adaptation; in-domain & cross-domain. Template
  for pair-specific attention. https://github.com/pz-white/DrugBAN
- **DrugBAN reusability** — Shi et al. *Nat. Mach. Intell.* (2024),
  s42256-024-00822-w. Clustering-based re-splits to stress-test generalization.
- **TransformerCPI** — Chen et al. *Bioinformatics* 36(16):4406 (2020).
- **GraphDTA** — Nguyen et al. *Bioinformatics* 37(8):1140 (2021).
- **MolTrans** — Huang, Xiao, Glass, Sun. *Bioinformatics* 37(6):830 (2021).
- **ESM-2 / ESMFold** — Lin et al. *Science* 379:1123 (2023). Protein LM used as
  the protein encoder (frozen + cached for CPU).

## 2. Peer-reviewed — geometry & structure-based generation

- **EGNN** — Satorras, Hoogeboom, Welling. *ICML* 2021. E(n)-equivariant GNN.
- **GVP-GNN** — Jing et al. *ICLR* 2021. Geometric vector perceptrons.
- **Pocket2Mol** — Peng et al. *ICML* 2022. Autoregressive pocket-conditioned 3D
  generation; notably low/stable strain.
- **DiffSBDD** — Schneuing et al. *Nature Computational Science* (Dec 2024);
  arXiv:2210.13695 (2022). SE(3)-equivariant diffusion; joint molecule +
  conformation; reflection-aware for stereochemistry.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC11659159
- **PoseBusters** — Buttenschoen et al. *Chemical Science* (2024). Physical-
  validity test suite; many AI poses are invalid → adopt as a Gen/Eval gate.
- **AutoDock Vina 1.2** — Eberhardt et al. *JCIM* (2021); orig. Trott & Olson
  *JCC* (2010). CPU-capable docking.
- **GNINA** — McNutt et al. *J. Cheminformatics* (2021). CNN-rescored docking.

## 3. Preprints (treat as hypotheses, verify before relying)

- **TargetDiff** — Guan et al. arXiv:2303.03543 (ICLR 2023). Equivariant
  diffusion for target-aware generation + affinity ranking.
- **PoseCheck** — Harris et al. arXiv:2308.07413 (2023). Generated SBDD
  molecules have more clashes, higher strain, fewer real interactions;
  **redocking masks these failures.** Core motivation for Eval independence.
  https://ar5iv.labs.arxiv.org/html/2308.07413
- **"Beyond Affinity" 1D/2D/3D SBDD benchmark** — arXiv:2601.14283 (2026).
  Reports an affinity–validity trade-off across ~15 models. *Not yet read in
  depth — flagged.*

## 4. Foundational (methods borrowed)

- **CLIP** — Radford et al. *ICML* 2021 (contrastive align).
- **BLIP** — Li et al. 2022 (align-then-match; ITC + ITM). Borrow the pattern,
  not the vision-language implementation.
- **ChemBERTa / ChemBERTa-2** — Chithrananda et al. 2020 / Ahmad et al. 2022.
- **Human / C. elegans DTI data** — lineage from Liu et al. *Bioinformatics*
  (2015) "highly credible negatives"; reused widely (the source of easy-negative
  inflation to watch for).
- **CrossDocked2020** — Francoeur et al. *JCIM* (2020). **PDBbind**,
  **Binding MOAD** — standard protein–ligand complex sets for Gen.

## 5. Cross-cutting lesson

Independent benchmarks (PoseCheck; DrugBAN reusability; the 2026 SBDD benchmark)
agree that headline numbers collapse under honest cold splits and physical-
validity checks. ESP-DTI's contribution should be **survival under that
scrutiny**, not leaderboard peaks.
