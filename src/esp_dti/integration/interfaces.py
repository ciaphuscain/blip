"""Typed data contracts between the three subsystems (project spec Part VIII).

These are plain dataclasses (no torch) so they are importable and testable on a
CPU-only box with no ML stack. Every contract carries version + provenance
fields so that any downstream artifact can be traced back to the exact models
and preprocessing that produced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BlipPrediction:
    """Output of ESP-DTI-BLIP for one (drug, protein) pair."""

    drug_id: str
    protein_id: str
    score: float  # raw interaction score (logit / similarity)
    probability: float | None = None  # calibrated on validation only
    binary: int | None = None  # thresholded decision, with documented threshold
    uncertainty: float | None = None
    out_of_distribution: bool = False  # flag when pair is outside demonstrated range
    pair_embedding: list[float] | None = None
    model_version: str = ""
    preprocessing_version: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenCandidate:
    """A molecule produced by ESP-DTI-Gen, conditioned on a pocket."""

    candidate_id: str
    protein_id: str
    pocket_id: str
    smiles: str | None = None  # reconstructed; None if reconstruction failed
    atom_types: list[str] = field(default_factory=list)
    coordinates: list[list[float]] = field(default_factory=list)  # [N,3]
    bonds: list[tuple[int, int, int]] = field(default_factory=list)  # (i, j, order)
    stereo_notes: str = ""
    reconstruction_ok: bool = False
    validity_notes: str = ""  # why reconstruction/sanitization failed, if it did
    sampling_metadata: dict[str, Any] = field(default_factory=dict)
    model_version: str = ""


@dataclass
class EvalReport:
    """Independent evaluation of one candidate (ESP-DTI-Eval)."""

    candidate_id: str
    protein_id: str
    pocket_id: str
    # Hard gates (rejection criteria) kept separate from soft objectives.
    rejected: bool = False
    rejection_reasons: list[str] = field(default_factory=list)
    chemical_validity: dict[str, Any] = field(default_factory=dict)
    geometry: dict[str, Any] = field(default_factory=dict)  # strain, clashes, PoseBusters
    blip_signal: dict[str, Any] = field(default_factory=dict)  # score + OOD guard
    docking: dict[str, Any] = field(default_factory=dict)  # Vina score, pose plausibility
    admet: dict[str, Any] = field(default_factory=dict)  # estimates (flagged as such)
    synthetic_accessibility: dict[str, Any] = field(default_factory=dict)
    molecular_dynamics: dict[str, Any] = field(default_factory=dict)  # optional
    # Soft multi-objective ranking (Pareto-based).
    objective_scores: dict[str, float] = field(default_factory=dict)
    rank: int | None = None
    uncertainty: dict[str, Any] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)
    evaluator_versions: dict[str, str] = field(default_factory=dict)
