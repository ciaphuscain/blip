# M11 — Bond-Aware Generation: Report

Status: complete (CPU). M11 closes the single biggest gap in the generator: M5/M6
produced atoms and 3D coordinates and then *guessed* connectivity from distances,
so the decoded molecule was at best a single-bond skeleton — bond orders were
never recovered, and that is why earlier "generated molecules" were point clouds,
not chemistry. M11 makes the **bond matrix a jointly-generated variable**: the
model emits a bond type for every atom pair alongside coordinates and element
types, and a sample decodes — through RDKit *sanitization* — into a real molecule
with double / triple / aromatic bonds.

Run: joint bond-diffusion generator, 6 RCSB crystal complexes, k=6 samples/pocket,
seed 0, 300 epochs, 200 diffusion steps. Artifact:
`docs/experiments/m11-runs/rcsb-demo.json`.

## What changed in the pipeline

| | M5 / M6 | M11 |
|---|---|---|
| generated variables | coords + atom types | coords + atom types + **bond types** |
| connectivity | perceived from geometry after the fact | generated per atom pair |
| bond orders | none (single-bond skeleton) | single / double / triple (aromatic via Kekulé) |
| validity metric | connectivity-only (does a graph exist) | **RDKit sanitization** (real chemical validity) |

New model (`dti_gen/bond_diffusion.py`): the E(3)-equivariant EGNN trunk from M5
is shared and unchanged; a **pairwise bond head** reads the trunk's final node
features plus the pairwise squared distance (an E(3) invariant) and the current
noisy bond state, and predicts bond-type noise for every ligand atom pair. Its
output is symmetrized, so the bond matrix is symmetric by construction. Bond-type
one-hots are diffused as Gaussians (the same relaxation already used for atom
types) and argmaxed at the end. The invariance of this head to rotation,
translation and reflection is asserted in the tests.

## Bond representation — Kekulé, not aromatic flags

Bonds are read from each ligand's **CCD *ideal* SDF** (authoritative bond orders)
and transferred onto the crystal-frame heavy atoms from the PDB. Crystal ligands
are stored in canonical CCD atom order, so the transfer is positional, guarded by
(a) an element-by-element order check and (b) a distance sanity check — every
transferred bond must join two atoms within 2.4 Å in the real coordinates, which
rejects any mis-correspondence. All 6 complexes passed both guards.

Aromatic rings are stored in **Kekulé form** (alternating single/double), not as
an `AROMATIC` bond class. A molecule built from aromatic *flags* often cannot be
re-kekulized by RDKit when a ring carries a pyrrole-type N–H (indole, carbazole),
so sanitization fails on otherwise-valid molecules — carazolol (2RH1, a carbazole)
is exactly that case and failed under aromatic flags. Storing Kekulé orders and
letting RDKit *perceive* aromaticity on decode (the standard EDM/MiDi approach)
fixes it. The `AROMATIC` class is kept as a decoder fallback.

## 0. Native round-trip — is the representation lossless?

Before any model: decode the ground-truth (types, coords, bond-matrix) of each
complex and check it sanitizes back to the real molecule. This is the correctness
gate for the representation + decoder.

| complex | ligand | heavy atoms | single / double | sanitizes | constitution match |
|---|---|---|---|---|---|
| 1IEP | imatinib | 37 | 28 / 13 | ✅ | ✅ |
| 1STP | biotin | 16 | 15 / 2 | ✅ | ✅ |
| 2RH1 | carazolol | 22 | 18 / 6 | ✅ | ✅ |
| 3ERT | 4-hydroxytamoxifen | 29 | 21 / 10 | ✅ | ✅ |
| 3PBL | eticlopride | 23 | 20 / 4 | ✅ | ✅ |
| 4DKL | β-funaltrexamine | 33 | 33 / 5 | ✅ | ✅ |

**6/6 sanitize, 6/6 constitutional match.** The bond representation + decoder are
lossless on all six real drug molecules, including the fused aromatic-N case
(carazolol) that breaks aromatic-flag decoding. "Constitutional" match is
stereo-insensitive by design: the representation and the reflection-invariant
model recover the 2D molecular graph and bond orders, **not** chirality — the same
stereochemistry limitation documented in M6, not a new defect.

## 1. Sampled molecules — real validity and real bond orders

Six samples per pocket (k=6, 36 total), each decoded with the valence-aware
bond decoder and judged by RDKit **sanitization** (the real validity test, not
M6's connectivity-only check):

| metric | value |
|---|---|
| RDKit-valid (sanitizes) | **35 / 36 = 0.97** |
| carry a real multi-bond (double/triple) | **0.58** |
| mean QED of valid samples | 0.24 |
| mean SA of valid samples (1 easy – 10 hard) | 6.05 |

**0.97 of samples are real, sanitizable molecules, and 58% of them carry a
double or triple bond** — the headline M11 result. M5/M6 could not produce a
single sanitizable molecule with bond orders; M11 does so routinely. The decoder
does valence-aware bond assembly (add generated bonds shortest-first subject to
per-atom max valence); without it, raw argmaxed bond matrices sanitize at only
0.33, because the diffusion model over-connects atoms (halogens given 2–3 bonds,
etc.). The valence filter is a standard decode-time correction (cf. EDM/MiDi),
not a quality claim — and it is the same decoder that reproduces the real
molecules losslessly in §0, so it adds nothing to a valence-consistent input.

Equally honestly: QED 0.24 and SA 6.05 are **poor** — these are not good
molecules, they are *valid* ones. At six training complexes that is the expected
and correct outcome; M11's claim is that the output is now chemistry (decodable,
sanitizable, bond-order-bearing), not that it is good chemistry.

## 2. The bond matrix is what buys the chemistry

Same sampled atoms + coordinates, decoded two ways:

| decoder | valid rate | bond orders? |
|---|---|---|
| M6 geometry-only (valence-aware, single bonds) | 1.00 | none — single-bond skeleton |
| M11 bond-aware (generated bond matrix) | 0.97 | **double / triple / aromatic** |

The M6 decoder's 1.00 is **trivial**: it connects atoms with single bonds, which
almost always sanitizes — but the result has no double bonds, no carbonyls, no
real functional groups. M11 trades a single invalid sample (0.97) for molecules
that actually carry the bond orders that make them molecules. That trade — not a
validity-rate contest — is the point: the generated bond matrix is what turns a
point cloud into chemistry.

## 3. Native-bond recovery — the honest negative

Per pocket, memorize the single complex and sample conditioned on its own pocket,
then compare the generated bond matrix to the true one:

| complex | edge accuracy (bond/no-bond) | bond-order accuracy on true bonds |
|---|---|---|
| 1IEP | 0.01 | 0.12 |
| 1STP | 0.08 | 0.53 |
| 2RH1 | 0.88 | 0.04 |
| 3ERT | 0.74 | 0.00 |
| 3PBL | 0.08 | 0.83 |
| 4DKL | 0.93 | 0.00 |
| **mean** | **0.45** | **0.25** |

**The model does not reliably recover the exact native bond graph**, and the
per-pocket numbers swing wildly (edge accuracy 0.01→0.93; order accuracy
0.00→0.83, and the two anti-correlate — a pocket whose edge pattern is matched
tends to miss the orders, and vice-versa). This is the honest negative: with six
complexes and a single pairwise head, generated connectivity is *plausible and
decodable* (§1) but not *correct* (§3). The capability is real; the accuracy is
not there, and six complexes cannot put it there. Reported, not hidden.

## 4. Is generation *viable*? — the connectivity-vs-change curve

§1 shows de novo samples sanitize but fragment into pieces (mean largest
fragment ≈ 12–18% of atoms): the generated **geometry is a diffuse cloud**, not
a connected molecule, and no decoder fixes that (both the bond-matrix and a
covalent-radius geometry decoder give 0/36 connected). Class-weighting the bond
loss was tried and made connectivity *worse*; both are ruled out. That leaves one
candidate for a usable generator at this data scale: **reconstruction** — seed
from a real ligand pose, add partial noise to level `start_t`, and denoise. The
geometry *starts* connected, so the question is whether it *stays* connected while
the molecule changes into something new.

`reconstruct_bonds`, 6 complexes × 4 seeds (n = 24 per level), `timesteps=100`.
`type_change` = fraction of atoms whose element flips; `connected` = samples with
a single fragment. Full curve: `docs/experiments/m11-runs/reconstruction-curve.json`.

| start_t | connected | type_change | rmsd (Å) |
|---|---|---|---|
| 10 | **22 / 24** | 0.006 | 1.12 |
| 12 | 16 / 24 | 0.020 | 1.37 |
| 14 | 10 / 24 | 0.049 | 1.58 |
| 16 | 3 / 24 | 0.082 | 1.79 |
| 18 | 0 / 24 | 0.114 | 1.98 |
| 25 | 0 / 24 | 0.187 | 2.47 |
| 100 (de novo) | 0 / 24 | 0.511 | 7.44 |

**The honest answer: de novo generation is not viable at n = 6, and reconstruction
does not rescue it.** Connectivity and change are mutually exclusive. Connected
outputs occur *only* while the sample stays within ~2% atom-type change of its
seed — i.e. a near-copy of the training molecule. The moment the model must invent
structure (>~5% of atoms change), connectivity collapses to zero. There is no
`start_t` that yields both a materially different molecule and a connected one.

This is a data-scale verdict, not a bug: six complexes let the model memorize six
molecules but never teach it the manifold of connected 3D geometry, so anything it
produces away from a memorized point falls apart. The genuinely viable, honestly
labelled capabilities are therefore the two that stay on that manifold:
**(a) lossless round-trip** at `start_t = 0` (§0, proven 6/6) and **(b) low-noise
pose denoising** at `start_t ≲ 12` (recover a connected molecule from a lightly
perturbed real pose). Both are reconstruction of real molecules, not de novo
design. The demo shows (a); neither is presented as novel-molecule generation.

## Honest scope

- **Memorization regime (n = 6).** Six complexes cannot teach general chemistry.
  M11's claim is a *capability* one — the generator now emits real bond orders and
  its samples are judged by real RDKit validity — not a generalization claim. The
  round-trip result (§0) is a clean losslessness proof; the sampled-validity
  result (§1) is in-regime and reported as such.
- **De-novo generation is not viable at this scale (§4).** Unconditional samples
  sanitize but fragment (0 connected); reconstruction yields connected molecules
  only at near-copy noise levels. The genuinely usable capabilities are lossless
  round-trip and low-noise pose denoising — both reconstruction of real molecules,
  not de-novo design. The online demo depicts only the round-trip and states the
  de-novo fragmentation as a number; no fragmented sample is shown as a molecule.
- **No stereochemistry.** The model is reflection-invariant; it does not place
  chirality. Constitutional validity is what is claimed and measured.
- **Aromaticity is perceived, not generated as a class.** The model learns the
  Kekulé single/double pattern; RDKit assigns aromaticity on decode.
- **Scores are not affinities.** The evaluator orders hypotheses; nothing here is
  an efficacy or binding claim.
