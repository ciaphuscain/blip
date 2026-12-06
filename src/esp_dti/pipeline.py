"""ESP-DTI integrated workflow (M8): generate → evaluate, with provenance.

Formal, minimal interfaces that wire ESP-DTI-Gen (M6) to ESP-DTI-Eval (M7) into
one reproducible pipeline that emits candidate reports. The governing rule for
this milestone is **hide nothing**: every generated candidate is carried through,
invalid ones included and flagged, generation quality is reported under both
decoders, and any per-candidate failure is captured as data rather than dropped.

The generator and evaluator stay decoupled — the generator produces (coords,
atom-types); the pipeline decodes those to molecules and hands them, plus the
pocket geometry, to the independent evaluator. Swapping either side only requires
honoring the small Protocols below.

Relation to `esp_dti.integration.interfaces`: that module holds the formal
Part-VIII cross-subsystem *data contracts* (BlipPrediction / GenCandidate /
EvalReport) with full provenance fields. This module is the concrete M8 workflow
and its serializable report records (`CandidateRecord` / `PocketReport`); the two
are complementary (contracts vs. runnable pipeline), not competing.
"""

from __future__ import annotations

import datetime as _dt
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np

from esp_dti.dti_eval.docking import PocketSpec, PoseScoreProxy, build_validated_proxy
from esp_dti.dti_eval.rank import Candidate, compose_and_rank, evaluate_one
from esp_dti.dti_gen.eval_gen import evaluate_samples
from esp_dti.dti_gen.represent import (
    LIGAND_ELEMENTS,
    POCKET_ELEMENTS,
    decode_to_mol_valence,
)


class SupportsSample(Protocol):
    """Minimal generator contract the pipeline depends on."""

    def sample(self, example, n_atoms: int | None = None, *,
               use_size_prior: bool = False, seed=None): ...


# --------------------------------------------------------------------------- #
# provenance
# --------------------------------------------------------------------------- #

def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=5, check=False)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _versions() -> dict:
    out = {}
    for pkg in ("numpy", "torch", "rdkit"):
        try:
            out[pkg] = __import__("importlib.metadata", fromlist=["version"]).version(pkg)
        except Exception:  # noqa: BLE001
            out[pkg] = "unknown"
    return out


@dataclass
class Provenance:
    created_utc: str
    git_commit: str | None
    versions: dict
    seed: int
    generator: dict
    decoder: str
    notes: list[str] = field(default_factory=list)

    @classmethod
    def capture(cls, *, seed: int, generator: dict, decoder: str,
                notes: list[str] | None = None) -> Provenance:
        return cls(created_utc=_dt.datetime.now(_dt.timezone.utc).isoformat(),
                   git_commit=_git_commit(), versions=_versions(), seed=seed,
                   generator=generator, decoder=decoder, notes=notes or [])


# --------------------------------------------------------------------------- #
# records
# --------------------------------------------------------------------------- #

@dataclass
class CandidateRecord:
    cid: str
    source: str                 # "generated" | "native" | "reference"
    rank: int | None
    valid: bool
    composite: float | None
    smiles: str | None
    n_atoms: int | None
    decode_flags: list[str]
    evaluation: dict
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PocketReport:
    pocket_id: str
    n_generated: int
    generation_quality: dict    # both-decoder validity, containment, clash, ...
    docking_validation: dict
    candidates: list[CandidateRecord]
    provenance: dict

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


# --------------------------------------------------------------------------- #
# generated sample -> candidate
# --------------------------------------------------------------------------- #

def _elements(type_idx) -> list[str]:
    return [LIGAND_ELEMENTS[int(t)] for t in type_idx]


def _candidate_from_sample(cid, coords, type_idx):
    """Decode a generated (coords, types) sample to a ranking Candidate, keeping
    decode flags and never raising (a decode failure becomes a flagged, invalid
    candidate rather than a dropped one)."""
    try:
        mol, flags = decode_to_mol_valence(type_idx, coords)
    except Exception as e:  # noqa: BLE001
        return Candidate(cid=cid, smiles=None), [f"decode_raised:{type(e).__name__}"], None
    cand = Candidate(cid=cid, mol=mol, pose_coords=np.asarray(coords, dtype=float),
                     pose_elements=_elements(type_idx))
    return cand, list(flags), mol


def _pocket_spec(example) -> PocketSpec:
    return PocketSpec(np.asarray(example.pocket_coords, dtype=float),
                      [POCKET_ELEMENTS[int(t)] for t in example.pocket_types])


# --------------------------------------------------------------------------- #
# the workflow
# --------------------------------------------------------------------------- #

def run_generate_evaluate(generator: SupportsSample, examples, *,
                          n_candidates: int = 8, seed: int = 0,
                          include_native: bool = True,
                          docking_proxy: PoseScoreProxy | None = None,
                          generator_meta: dict | None = None) -> list[PocketReport]:
    """For each pocket: sample candidates, decode, evaluate independently, rank,
    and emit a report. `docking_proxy` is validated once (on the given examples'
    native poses) if not supplied; ranking uses docking only if it passed.

    Returns one PocketReport per example. Nothing is hidden: invalid generated
    candidates and decode failures appear in the report, flagged."""
    if docking_proxy is None:
        complexes = [{"pdb_id": e.pdb_id, "lig_coords": e.ligand_coords,
                      "lig_elements": _elements(e.ligand_types),
                      "pocket": _pocket_spec(e)} for e in examples]
        docking_proxy = build_validated_proxy(complexes, seed=seed)

    prov = Provenance.capture(seed=seed, generator=generator_meta or {},
                              decoder="decode_to_mol_valence",
                              notes=[("generated molecules are single-bond "
                                      "connectivity graphs (bond orders not "
                                      "perceived); docking is a validated geometric "
                                      "proxy, not an affinity")])

    reports = []
    for ex in examples:
        pocket = _pocket_spec(ex)

        raw_samples, cand_specs = [], []
        for s in range(n_candidates):
            coords, type_idx = generator.sample(ex, use_size_prior=True, seed=seed + s)
            raw_samples.append((coords, type_idx))
            cand, flags, _mol = _candidate_from_sample(f"{ex.pdb_id}_gen{s}", coords, type_idx)
            cand_specs.append((cand, flags))

        gen_quality = evaluate_samples(raw_samples, ex)

        evals, flag_map = [], {}
        for cand, flags in cand_specs:
            e = evaluate_one(cand, pocket=pocket, proxy=docking_proxy)
            evals.append(e)
            flag_map[cand.cid] = flags
        native_cids = set()
        if include_native:
            # native smiles may be None if no SDF was supplied; the evaluator then
            # records it as invalid rather than guessing a structure.
            native = Candidate(cid=f"{ex.pdb_id}_native", smiles=ex.smiles,
                               pose_coords=np.asarray(ex.ligand_coords, dtype=float),
                               pose_elements=_elements(ex.ligand_types))
            e = evaluate_one(native, pocket=pocket, proxy=docking_proxy)
            evals.append(e)
            flag_map[native.cid] = ["native_reference_pose"]
            native_cids.add(native.cid)

        ranked = compose_and_rank(evals, proxy=docking_proxy)

        records = []
        for e in ranked:
            chem = e.chem or {}
            records.append(CandidateRecord(
                cid=e.cid,
                source=("native" if e.cid in native_cids else "generated"),
                rank=e.rank, valid=e.valid, composite=e.composite,
                smiles=chem.get("smiles"), n_atoms=chem.get("heavy_atoms"),
                decode_flags=flag_map.get(e.cid, []),
                evaluation=e.to_dict(),
                error=(chem.get("error") if not e.valid else None)))

        reports.append(PocketReport(
            pocket_id=ex.pdb_id, n_generated=n_candidates,
            generation_quality=gen_quality,
            docking_validation=docking_proxy.validation,
            candidates=records, provenance=asdict(prov)))
    return reports


def report_to_markdown(report: PocketReport) -> str:
    """Human-readable candidate report for one pocket."""
    gq = report.generation_quality
    lines = [f"## Pocket {report.pocket_id}", ""]
    lines.append(f"- generated candidates: {report.n_generated}")
    lines.append(f"- connectivity-valid rate: {gq.get('validity_rate')} "
                 f"(RDKit-perception rate: {gq.get('validity_rate_perceive')})")
    lines.append(f"- mean pocket containment: {gq.get('mean_pocket_containment')}")
    lines.append(f"- docking proxy validated: {report.docking_validation.get('passed')}")
    lines.append("")
    lines.append("| rank | candidate | source | valid | composite | QED | SMILES | flags |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for c in report.candidates:
        qed = (c.evaluation.get("chem") or {}).get("qed")
        flags = ",".join(c.evaluation.get("flags", [])) or "—"
        smi = (c.smiles or "—")
        smi = smi if len(smi) <= 40 else smi[:37] + "..."
        comp = f"{c.composite:.4f}" if c.composite is not None else "n/a"
        lines.append(f"| {c.rank} | {c.cid} | {c.source} | {c.valid} | {comp} | "
                     f"{qed} | {smi} | {flags} |")
    return "\n".join(lines)
