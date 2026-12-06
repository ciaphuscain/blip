# M4 — Structural Data Ingestion: Report

Status: complete (CPU). M4 builds the structural-ingestion pipeline for the
generation track (ESP-DTI-Gen): parse → prep → pocket extraction → quality
filtering → leakage-controlled splits → frozen manifest. Validated on synthetic
fixtures (unit tests) and on six real protein-ligand complexes from RCSB PDB.

Exit criterion — *structural training examples reproducible & valid* — is met:
the pipeline turns raw complexes into reproducible, hashed, leakage-audited
pocket/ligand examples, with every example carrying an honest quality report.

## What M4 delivers (`esp_dti.structural`)

- `parse.py` — dependency-free, fixed-column PDB ATOM/HETATM parser → typed atom
  arrays (element, coords, residue, chain, altloc, occupancy); resolution from
  `REMARK 2`. Ligand as an RDKit mol from an SDF (bond orders known) or, as a
  flagged fallback, perceived from a PDB block.
- `prep.py` — chain selection, deterministic altLoc resolution (highest
  occupancy), and partitioning that **keeps and flags** waters / metals /
  cofactors rather than blanket-stripping them (per the dataset plan).
- `pocket.py` — pocket = protein residues with any atom within a cutoff
  (default 8 Å) of any ligand heavy atom (scipy KD-tree); returns residues,
  atom mask, center, and a one-letter residue signature.
- `quality.py` — resolution, ligand heavy-atom range, allowed elements,
  min-pocket-residues; non-fatal flags for possible covalent ligand and steric
  clash. Nothing is dropped silently.
- `splits.py` — leakage-controlled cluster-cold splits (protein via M1
  MinHash-LSH, ligand via M1 Tanimoto connected components, or exact pocket
  signature) + `audit_structural_split` confirming no shared cluster/signature
  across the train/test boundary.
- `manifest.py` — frozen, content-hashed manifest (compact records + split +
  audit) for reproducibility.
- `scripts/run_m4.py` — driver (reads PDB/SDF as data; run with `-I`).

No structural-biology library is available here (no Biopython/ProDy/OpenBabel),
so everything is RDKit + numpy + scipy. CPU-only.

## Real-data validation (RCSB PDB)

`files.rcsb.org` was added to the environment allowlist (the only network change
this milestone needed). Six canonical complexes were fetched, ingested with
curated ligand codes, and given idealized ligand SDFs for reliable SMILES:

| PDB | Ligand | Heavy atoms | Pocket residues | Resolution (Å) | SMILES | Notes |
|---|---|---|---|---|---|---|
| 1IEP | STI (imatinib) | 37 | 62 | 2.1 | ✓ | Abl kinase |
| 1STP | BTN (biotin) | 16 | 46 | 2.6 | ✓ | streptavidin |
| 2RH1 | CAU (carazolol) | 22 | 53 | 2.4 | ✓ | β2-adrenergic GPCR |
| 3ERT | OHT (4-OH-tamoxifen) | 29 | 54 | 1.9 | ✓ | estrogen receptor |
| 3PBL | ETQ (eticlopride) | 23 | 51 | 2.89 | ✓ | D3 dopamine GPCR |
| 4DKL | BF0 (β-funaltrexamine) | 33 | 49 | 2.8 | ✓ | **flagged covalent** |

All six pass the quality filters; SMILES recovered correctly for every ligand
(verified chemically, e.g. biotin's thiophene-urea + valerate, imatinib's
pyridine-pyrimidine-piperazine). The leakage-controlled ligand-cluster-cold
split (train 3 / val 1 / test 2) audits clean. Manifest + content hash:
`docs/experiments/m4-runs/rcsb-demo/manifest.json`.

### Two findings surfaced by the real data

1. **Covalent detection works.** 4DKL's β-funaltrexamine is covalently bound to
   the receptor; the quality check flagged `possible_covalent_ligand` from the
   sub-2.1 Å ligand-protein contact. Covalent complexes are kept but flagged (a
   generator should not treat them as non-covalent poses).
2. **"Largest HETATM" is not the ligand.** For 2RH1 the largest hetero group is
   cholesterol (CLR, 84 atoms), not the real ligand carazolol (CAU, 22). The
   auto-selection heuristic would pick the crystallization additive — which is
   exactly why curated ligand codes (PDBbind/CrossDocked style) are required.
   The driver takes an explicit `pdbid:RESNAME` map; auto-selection is a
   documented fallback only.

## Limitations (honest)

1. **Scale.** Six complexes validate the *pipeline*, not a training corpus. A
   real generation dataset needs PDBbind / CrossDocked2020 / Binding MOAD
   (thousands of pockets). Those hosts are blocked here and the archives are
   large; ingesting them is gated on network + disk, not on code — `run_m4.py`
   already consumes a directory of PDB(+SDF) files.
2. **PDB only, not mmCIF.** Large/modern entries are mmCIF-only; a parser
   extension (or a converter) is future work. The fixed-column PDB path covers
   PDBbind/CrossDocked, which ship PDB + SDF/MOL2.
3. **Ligand bond perception is weak without an SDF.** The PDB-block fallback
   failed to produce SMILES for all six real ligands (complex rings); reliable
   SMILES came from the idealized SDFs. Production ingestion should always pair a
   complex with its ligand SDF/MOL2 (both datasets provide these).
4. **Idealized vs. bound geometry.** SMILES/bond orders come from the ideal SDF;
   the 3D coordinates used for the pocket and for generation come from the bound
   PDB HETATM. Identity and geometry are sourced separately and that split is
   recorded.
5. **Pocket definition is distance-based** (8 Å to any ligand heavy atom), not
   cavity-detection; adequate for conditioning, documented as a choice.
6. **Approximate protein homology** (MinHash-LSH, inherited from M1); MMseqs2 is
   the accurate upgrade for large-scale splits.

## Reproduction

```bash
# fetch complexes + idealized ligand SDFs (files.rcsb.org must be allowed)
for id in 1IEP 1STP 2RH1 3ERT 3PBL 4DKL; do
  curl -s -o $id.pdb "https://files.rcsb.org/download/$id.pdb"; done
for c in STI BTN CAU OHT ETQ BF0; do
  curl -s -o ligsdf/$c.sdf "https://files.rcsb.org/ligands/download/${c}_ideal.sdf"; done

python -I scripts/run_m4.py --pdb-dir <dir> \
  --ligands 1IEP:STI,3PBL:ETQ,4DKL:BF0,2RH1:CAU,1STP:BTN,3ERT:OHT \
  --ligand-sdf-dir <dir>/ligsdf --split-by ligand \
  --out-dir docs/experiments/m4-runs/rcsb-demo
```

## Tests

`tests/test_structural_m4.py` — 13 tests on synthetic complexes: parsing
(elements/resolution/bad coords), prep (water/metal partition, altLoc
resolution), pocket (near-only selection, cutoff monotonicity), quality
(pass/fail reasons, covalent flag), end-to-end ingest (PDB-perceived and
SDF-ligand paths), leakage-controlled split + audit, deterministic manifest
hash. Full suite: **80 passed**.

## Handoff to M5

- Ingest a real corpus (PDBbind/CrossDocked/MOAD) through `run_m4.py` once the
  data is reachable; freeze manifests per the M1 leakage protocols.
- Add an mmCIF path.
- Feed pockets (residues + coords + optional ESM-2 features) and ligand
  heavy-atom graphs into the M5 pocket encoder + generative baseline.
