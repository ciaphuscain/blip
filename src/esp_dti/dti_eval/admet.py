"""ADMET-oriented property panel + developability rules (M7).

No ADMET *model* is trained here. Instead this reuses the RDKit descriptors from
`chem` and applies transparent, literature-standard rule sets that correlate with
absorption/developability, plus a couple of simple physicochemical heuristics.
Every rule is named and its thresholds are explicit, so a reader can see exactly
what was applied and disagree with it.

Rule sets:
  * Lipinski Ro5 (Lipinski 1997) — oral absorption heuristic.
  * Veber (Veber 2002) — rotatable bonds ≤10, TPSA ≤140.
  * Ghose (Ghose 1999) — MW 160–480, logP −0.4..5.6, 20–70 atoms, MR 40–130.
  * Lead-likeness (Teague 1999) — MW ≤350, logP ≤3.5.
  * GI-absorption / BBB heuristics — coarse TPSA·logP flags (Egan-style egg idea,
    simplified), explicitly labeled as coarse.

Returns verdicts and the reasons behind them; callers decide how to weight them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class AdmetReport:
    passes_ro5: bool
    lipinski_violations: int
    passes_veber: bool
    passes_ghose: bool
    is_lead_like: bool
    high_gi_absorption: bool
    bbb_permeant_heuristic: bool
    reasons: dict

    def to_dict(self) -> dict:
        return asdict(self)


def analyze(mol) -> AdmetReport:
    from rdkit.Chem import Crippen, Descriptors, Lipinski

    mw = float(Descriptors.MolWt(mol))
    logp = float(Crippen.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rot = int(Lipinski.NumRotatableBonds(mol))
    mr = float(Crippen.MolMR(mol))
    n_atoms = int(mol.GetNumAtoms())

    viol = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    veber = rot <= 10 and tpsa <= 140.0
    ghose = (160 <= mw <= 480 and -0.4 <= logp <= 5.6
             and 20 <= n_atoms <= 70 and 40 <= mr <= 130)
    lead_like = mw <= 350 and logp <= 3.5
    # Egan-style coarse absorption egg: good passive GI absorption tends to need
    # moderate lipophilicity and limited polar surface area.
    high_gi = tpsa <= 131.6 and logp <= 5.88
    # Very coarse BBB heuristic (Clark-style): low TPSA favors CNS penetration.
    bbb = tpsa <= 90.0 and 1.0 <= logp <= 4.0

    reasons = {
        "mw": round(mw, 2), "logp": round(logp, 3), "tpsa": round(tpsa, 2),
        "hbd": hbd, "hba": hba, "rotatable_bonds": rot,
        "molar_refractivity": round(mr, 2), "n_atoms": n_atoms,
        "ro5_failed_terms": [name for name, bad in
                             [("MW>500", mw > 500), ("logP>5", logp > 5),
                              ("HBD>5", hbd > 5), ("HBA>10", hba > 10)] if bad],
    }
    return AdmetReport(
        passes_ro5=bool(viol <= 1), lipinski_violations=int(viol),
        passes_veber=bool(veber), passes_ghose=bool(ghose),
        is_lead_like=bool(lead_like), high_gi_absorption=bool(high_gi),
        bbb_permeant_heuristic=bool(bbb), reasons=reasons,
    )
