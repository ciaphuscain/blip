"""Quality filtering and validity checks for structural examples (M4).

Filters follow the dataset plan and standard SBDD practice. Nothing here
silently drops data: every example gets a report with pass/fail, the reasons it
failed, and non-fatal flags (e.g. covalent ligand) for honest downstream use.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Drug-like organic elements; anything else in the ligand is suspicious.
ALLOWED_LIGAND_ELEMENTS = {"H", "C", "N", "O", "S", "P", "F", "CL", "BR", "I", "B"}
_COVALENT_MAX = 2.1   # Å: ligand-protein heavy-atom distance below this ~ covalent bond
_CLASH_MIN = 1.5      # Å: closer than this (and not covalent-plausible) ~ steric clash


@dataclass
class QualityConfig:
    max_resolution: float = 3.0        # Å; applied only when resolution known
    min_ligand_heavy: int = 6
    max_ligand_heavy: int = 70
    min_pocket_residues: int = 5
    require_known_resolution: bool = False


@dataclass
class StructuralQualityReport:
    passed: bool
    reasons: list = field(default_factory=list)   # fatal failures
    flags: list = field(default_factory=list)     # non-fatal observations
    metrics: dict = field(default_factory=dict)


def _ligand_heavy_coords_elements(lig_coords, lig_elements):
    el = np.array([e.upper() for e in lig_elements])
    heavy = el != "H"
    return np.asarray(lig_coords)[heavy], el[heavy]


def assess_quality(*, resolution, ligand_coords, ligand_elements,
                   protein_heavy_coords, n_pocket_residues,
                   cfg: QualityConfig | None = None) -> StructuralQualityReport:
    cfg = cfg or QualityConfig()
    reasons, flags, metrics = [], [], {}

    lc, le = _ligand_heavy_coords_elements(ligand_coords, ligand_elements)
    n_heavy = len(lc)
    metrics["ligand_heavy_atoms"] = n_heavy

    # resolution
    if resolution is not None:
        metrics["resolution"] = float(resolution)
        if resolution > cfg.max_resolution:
            reasons.append(f"resolution>{cfg.max_resolution} ({resolution})")
    elif cfg.require_known_resolution:
        reasons.append("resolution_unknown")
    else:
        flags.append("resolution_unknown")

    # ligand size
    if n_heavy < cfg.min_ligand_heavy:
        reasons.append(f"ligand_too_small({n_heavy}<{cfg.min_ligand_heavy})")
    if n_heavy > cfg.max_ligand_heavy:
        reasons.append(f"ligand_too_large({n_heavy}>{cfg.max_ligand_heavy})")

    # allowed elements
    bad = sorted({e for e in le.tolist() if e not in ALLOWED_LIGAND_ELEMENTS})
    if bad:
        reasons.append(f"disallowed_ligand_elements:{','.join(bad)}")

    # pocket size
    metrics["pocket_residues"] = int(n_pocket_residues)
    if n_pocket_residues < cfg.min_pocket_residues:
        reasons.append(f"pocket_too_small({n_pocket_residues}<{cfg.min_pocket_residues})")

    # covalent / clash via nearest protein heavy atom
    phc = np.asarray(protein_heavy_coords).reshape(-1, 3)
    if len(lc) and len(phc):
        try:
            from scipy.spatial import cKDTree
            dmin, _ = cKDTree(phc).query(lc, k=1)
        except Exception:  # noqa: BLE001
            d = np.sqrt(((lc[:, None, :] - phc[None, :, :]) ** 2).sum(-1))
            dmin = d.min(axis=1)
        nearest = float(dmin.min())
        metrics["min_ligand_protein_dist"] = round(nearest, 3)
        if nearest < _CLASH_MIN:
            flags.append(f"possible_steric_clash({nearest:.2f}A)")
        elif nearest <= _COVALENT_MAX:
            flags.append(f"possible_covalent_ligand({nearest:.2f}A)")
    else:
        flags.append("no_distance_check")

    return StructuralQualityReport(passed=len(reasons) == 0, reasons=reasons,
                                   flags=flags, metrics=metrics)
