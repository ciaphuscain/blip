"""Self-contained ESP-DTI demo — the whole generate→evaluate stack in seconds.

Runs end-to-end on **synthetic** pockets (no data download, no network, CPU):
trains a tiny pocket-conditioned generator, samples candidates, decodes them,
evaluates them with the independent evaluator, and prints a ranked candidate
report. It also evaluates a couple of real reference SMILES so the chemistry /
drug-likeness / docking-gate machinery is visible without any external files.

This demonstrates that the plumbing works and is reproducible; it makes **no**
scientific claim — the pockets are random and the generator is untrained at any
useful scale (see docs/REPORT.md and docs/evidence-ledger.md for what is and is
not supported). For the real-data runs, use scripts/run_m4.py … run_m9.py with a
directory of PDB/SDF complexes (docs/reproduction.md).

    python -I scripts/demo.py
"""

from __future__ import annotations

import numpy as np

from esp_dti.dti_eval.docking import PocketSpec, build_validated_proxy
from esp_dti.dti_eval.rank import Candidate, rank_candidates
from esp_dti.dti_gen.generate import GenConfig, Generator
from esp_dti.dti_gen.represent import LIGAND_ELEMENTS, POCKET_ELEMENTS, GenExample
from esp_dti.pipeline import report_to_markdown, run_generate_evaluate


def synthetic_examples(n=4, seed=0):
    """A few random pockets with small random ligands and real SMILES labels so
    the native reference is a genuine molecule."""
    rng = np.random.default_rng(seed)
    smiles = ["c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
              "CN1CCC[C@H]1c1cccnc1"]
    exs = []
    for i in range(n):
        nl = int(rng.integers(6, 12))
        mp = int(rng.integers(25, 45))
        exs.append(GenExample(
            f"SYN{i}", rng.integers(1, 6, nl), rng.normal(0, 1.5, (nl, 3)),
            rng.integers(1, 5, mp), rng.normal(0, 6, (mp, 3)), np.zeros(3),
            smiles=smiles[i % len(smiles)]))
    return exs


def main():
    print("ESP-DTI self-contained demo (synthetic, CPU, no data download)\n" + "=" * 62)
    exs = synthetic_examples()

    print("\n[1/3] training a tiny flow generator on synthetic pockets...")
    gen = Generator(GenConfig(method="flow", epochs=20, timesteps=30, feat_dim=16,
                              hidden_dim=16, n_layers=2, batch_size=4, seed=0))
    hist = gen.train(exs)
    print(f"      done (loss {hist[0]['loss']:.2f} -> {hist[-1]['loss']:.2f})")

    print("\n[2/3] generate -> decode -> evaluate -> rank (one pocket shown)...")
    reports = run_generate_evaluate(gen, exs, n_candidates=4, seed=0,
                                    generator_meta={"method": "flow", "demo": True})
    print()
    print(report_to_markdown(reports[0]))

    print("\n[3/3] evaluator on real reference molecules (standalone ranking)...")
    complexes = [{"pdb_id": e.pdb_id, "lig_coords": e.ligand_coords,
                  "lig_elements": [LIGAND_ELEMENTS[int(t)] for t in e.ligand_types],
                  "pocket": PocketSpec(e.pocket_coords,
                                       [POCKET_ELEMENTS[int(t)] for t in e.pocket_types])}
                 for e in exs]
    proxy = build_validated_proxy(complexes, seed=0)
    refs = [Candidate("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
            Candidate("caffeine", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"),
            Candidate("benzoquinone(PAINS)", "O=C1C=CC(=O)C=C1"),
            Candidate("invalid", "not_a_smiles")]
    ranked = rank_candidates(refs, proxy=proxy)
    for e in ranked:
        qed = (e.chem or {}).get("qed")
        print(f"  #{e.rank} {e.cid:20s} valid={e.valid} composite={e.composite} "
              f"qed={qed} flags={e.flags}")

    print("\nDemo complete. This is plumbing-only; see docs/REPORT.md for what the "
          "numbers do and do not support.")


if __name__ == "__main__":
    main()
