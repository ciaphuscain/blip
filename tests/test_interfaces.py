"""Subsystem data-contract tests (no ML stack required)."""
from esp_dti.integration import BlipPrediction, GenCandidate, EvalReport


def test_blip_prediction_minimal():
    p = BlipPrediction(drug_id="D1", protein_id="P1", score=0.8)
    assert p.probability is None and p.out_of_distribution is False


def test_gen_candidate_tracks_failure():
    c = GenCandidate(candidate_id="C1", protein_id="P1", pocket_id="K1",
                     reconstruction_ok=False, validity_notes="valence error")
    assert c.smiles is None and c.reconstruction_ok is False


def test_eval_report_separates_hard_and_soft():
    r = EvalReport(candidate_id="C1", protein_id="P1", pocket_id="K1",
                   rejected=True, rejection_reasons=["steric clash"],
                   objective_scores={"docking": -7.2})
    assert r.rejected and "steric clash" in r.rejection_reasons
    assert r.objective_scores["docking"] == -7.2
