"""M7 ESP-DTI-Eval tests: chemical validation, PAINS, SA, ADMET rules, the
geometric docking proxy + its validation gate, and transparent ranking."""

import numpy as np
import pytest

pytest.importorskip("rdkit")

from esp_dti.dti_eval import admet, chem, sa
from esp_dti.dti_eval.docking import (
    ExternalDockingEngine,
    PocketSpec,
    PoseScoreProxy,
    make_decoy_poses,
    score_pose,
    validate_proxy,
)
from esp_dti.dti_eval.rank import Candidate, compose_and_rank, evaluate_one, rank_candidates

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
BENZOQUINONE = "O=C1C=CC(=O)C=C1"  # a PAINS alert (quinone)


# ---- chemical validation ----

def test_chem_valid_molecule_panel():
    r = chem.analyze(ASPIRIN)
    assert r.valid and r.smiles
    assert 170 < r.mol_weight < 190          # aspirin ~180.16
    assert 0.0 <= r.qed <= 1.0
    assert r.passes_ro5 and r.passes_veber
    assert r.h_donors == 1 and r.h_acceptors >= 3


def test_chem_invalid_smiles_is_a_verdict_not_a_crash():
    r = chem.analyze("not_a_smiles")
    assert r.valid is False and r.error == "unparseable_smiles"
    assert r.qed is None and r.mol_weight is None


def test_pains_flags_quinone():
    r = chem.analyze(BENZOQUINONE)
    assert r.valid
    assert len(r.pains_alerts) >= 1          # quinone matches a PAINS pattern


# ---- synthetic accessibility ----

def test_sa_score_available_and_ranged():
    assert sa.available(), f"SA scorer unavailable: {sa.load_error()}"
    from rdkit import Chem
    s = sa.synthetic_accessibility(Chem.MolFromSmiles(ASPIRIN))
    assert s is not None and 1.0 <= s <= 10.0
    assert s < 4.0                            # aspirin is easy to make


# ---- ADMET rules ----

def test_admet_rules_on_aspirin():
    from rdkit import Chem
    a = admet.analyze(Chem.MolFromSmiles(ASPIRIN))
    assert a.passes_ro5 and a.passes_veber
    assert "mw" in a.reasons and "logp" in a.reasons


# ---- docking proxy: pose scoring + validation gate ----

def _snug_complex(seed=0, displace=None):
    """A ligand whose atoms are well separated (~4 A apart, so their pocket
    shells don't collide) surrounded by pocket atoms in the attractive contact
    band (~3.7 A); optionally translate the ligand to make a wrong pose."""
    rng = np.random.default_rng(seed)
    lig = np.array([[0, 0, 0], [4.0, 0, 0], [0, 4.0, 0], [0, 0, 4.0]], dtype=float)
    lig_el = ["C", "C", "N", "O"]
    pk = []
    for a in lig:
        for _ in range(6):
            v = rng.normal(size=3)
            v /= np.linalg.norm(v) + 1e-9
            pk.append(a + 3.7 * v)
    pk = np.array(pk)
    pocket = PocketSpec(pk, ["C"] * len(pk))
    pose = lig if displace is None else lig + displace
    return pose, lig_el, pocket


def test_score_pose_prefers_native_over_displaced():
    native, el, pocket = _snug_complex()
    far, _, _ = _snug_complex(displace=np.array([6.0, 0.0, 0.0]))
    s_native = score_pose(native, el, pocket)
    s_far = score_pose(far, el, pocket)
    assert s_native > s_far


def test_score_pose_empty_inputs():
    pocket = PocketSpec(np.zeros((0, 3)), [])
    assert score_pose(np.zeros((0, 3)), [], pocket) == 0.0


def test_validate_proxy_passes_on_recognizable_complex():
    native, el, pocket = _snug_complex()
    cx = [{"pdb_id": "SYN", "lig_coords": native, "lig_elements": el, "pocket": pocket}]
    v = validate_proxy(cx, n_decoys=15, seed=1)
    assert v["passed"] is True
    assert v["native_best_rate"] == 1.0
    assert 0.0 <= v["mean_frac_decoys_below_native"] <= 1.0


def test_make_decoys_count_and_shape():
    native, _, _ = _snug_complex()
    decoys = make_decoy_poses(native, 7, seed=2)
    assert len(decoys) == 7 and all(d.shape == native.shape for d in decoys)


def test_external_engine_unavailable_here():
    eng = ExternalDockingEngine()
    assert eng.available() is False
    with pytest.raises(RuntimeError):
        eng.score()


# ---- ranking ----

def test_rank_keeps_invalid_last_and_orders_valid():
    cands = [Candidate("good", ASPIRIN), Candidate("bad", "xyz!!"),
             Candidate("caffeine", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C")]
    ranked = rank_candidates(cands)
    assert ranked[-1].cid == "bad" and ranked[-1].valid is False
    # valid candidates carry a composite and are sorted descending
    valid = [e for e in ranked if e.valid]
    comps = [e.composite for e in valid]
    assert comps == sorted(comps, reverse=True)


def test_docking_excluded_when_proxy_unvalidated():
    native, el, pocket = _snug_complex()
    unval = PoseScoreProxy(validated=False)
    e = evaluate_one(Candidate("c", ASPIRIN, pose_coords=native, pose_elements=el),
                     pocket=pocket, proxy=unval)
    assert e.docking_score is None
    assert e.docking_note == "docking_proxy_unvalidated_excluded"
    compose_and_rank([e], proxy=unval)
    assert "docking_excluded_unvalidated" in e.flags
    assert "docking" not in e.subscores["weights_used"]


def test_pose_free_candidate_redistributes_docking_weight():
    native, el, pocket = _snug_complex()
    val = PoseScoreProxy(validated=True)
    with_pose = evaluate_one(Candidate("p", ASPIRIN, pose_coords=native,
                                       pose_elements=el), pocket=pocket, proxy=val)
    no_pose = evaluate_one(Candidate("np", ASPIRIN), pocket=None, proxy=val)
    compose_and_rank([with_pose, no_pose], proxy=val)
    # pose-free candidate is scored without a docking term, not scored as worst
    assert "docking" not in no_pose.subscores["weights_used"]
    assert "no_docking_term" in no_pose.flags
    assert abs(sum(no_pose.subscores["weights_used"].values()) - 1.0) < 1e-6
