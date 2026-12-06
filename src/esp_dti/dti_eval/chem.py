"""Chemical validation and drug-likeness (M7).

Turns a candidate (SMILES or RDKit mol) into (a) a hard validity verdict and
(b) a panel of interpretable physicochemical descriptors plus the classic
rule-of-five / Veber developability rules and PAINS structural alerts. All
values come from RDKit; nothing is learned or fit here.

Honesty: these are *computed molecular properties and literature rules*, not
predictions of clinical success. A molecule passing Ro5 is not "a drug"; a PAINS
hit is a flag for assay interference, not proof of it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ChemReport:
    valid: bool
    smiles: str | None
    error: str | None
    # descriptor panel (None when invalid)
    mol_weight: float | None = None
    logp: float | None = None
    tpsa: float | None = None
    h_donors: int | None = None
    h_acceptors: int | None = None
    rotatable_bonds: int | None = None
    aromatic_rings: int | None = None
    fraction_csp3: float | None = None
    formal_charge: int | None = None
    heavy_atoms: int | None = None
    qed: float | None = None
    # rules / alerts
    lipinski_violations: int | None = None
    passes_ro5: bool | None = None
    passes_veber: bool | None = None
    pains_alerts: list[str] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _to_mol(candidate):
    """Accept a SMILES string or an RDKit mol; return (mol, smiles, error)."""
    from rdkit import Chem

    if isinstance(candidate, str):
        mol = Chem.MolFromSmiles(candidate)
        if mol is None:
            return None, None, "unparseable_smiles"
        return mol, Chem.MolToSmiles(mol), None
    # assume an RDKit mol; sanitize a copy so bad input is a verdict, not a crash
    try:
        mol = Chem.Mol(candidate)
        Chem.SanitizeMol(mol)
        return mol, Chem.MolToSmiles(mol), None
    except Exception as e:  # noqa: BLE001
        return None, None, f"sanitize_failed:{type(e).__name__}"


_PAINS_CATALOG = None


def _pains_catalog():
    global _PAINS_CATALOG
    if _PAINS_CATALOG is None:
        from rdkit.Chem import FilterCatalog

        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS_CATALOG = FilterCatalog.FilterCatalog(params)
    return _PAINS_CATALOG


def pains_alerts(mol) -> list[str]:
    """Names of matched PAINS structural alerts (empty = clean)."""
    cat = _pains_catalog()
    return [m.GetDescription() for m in cat.GetMatches(mol)]


def analyze(candidate) -> ChemReport:
    """Full chemical validation + descriptor + rule panel for one candidate."""
    from rdkit import Chem
    from rdkit.Chem import (
        QED,
        Crippen,
        Descriptors,
        Lipinski,
        rdMolDescriptors,
    )

    mol, smiles, err = _to_mol(candidate)
    if mol is None:
        return ChemReport(valid=False, smiles=None, error=err)

    mw = float(Descriptors.MolWt(mol))
    logp = float(Crippen.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rot = int(Lipinski.NumRotatableBonds(mol))

    # Lipinski Ro5: ≤1 violation of {MW≤500, logP≤5, HBD≤5, HBA≤10}
    viol = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    # Veber: rotatable ≤10 and TPSA ≤140
    veber = rot <= 10 and tpsa <= 140.0

    return ChemReport(
        valid=True, smiles=smiles, error=None,
        mol_weight=round(mw, 2), logp=round(logp, 3), tpsa=round(tpsa, 2),
        h_donors=hbd, h_acceptors=hba, rotatable_bonds=rot,
        aromatic_rings=int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        fraction_csp3=round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 3),
        formal_charge=int(Chem.GetFormalCharge(mol)),
        heavy_atoms=int(mol.GetNumHeavyAtoms()),
        qed=round(float(QED.qed(mol)), 4),
        lipinski_violations=int(viol), passes_ro5=bool(viol <= 1),
        passes_veber=bool(veber), pains_alerts=pains_alerts(mol),
    )
