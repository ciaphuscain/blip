"""Run manifest capture + round-trip (CPU, no torch required)."""
import json
from esp_dti.common.config import load_config
from esp_dti.common.run_manifest import RunManifest


def test_manifest_captures_device_and_hash(tmp_path):
    cfg = load_config(size="smoke")
    m = RunManifest.create("exp-smoke-001", cfg, seed=1, device_request="cpu",
                           research_question="wiring check")
    assert m.device_resolved == "cpu"
    assert m.config_hash
    assert m.compute["resolved_auto_device"] in ("cpu", "cuda", "mps")


def test_manifest_round_trips(tmp_path):
    m = RunManifest.create("exp-002", {"a": 1}, device_request="cpu")
    p = m.save(tmp_path / "run.json")
    loaded = json.loads(p.read_text())
    assert loaded["experiment_id"] == "exp-002"
    assert loaded["device_resolved"] == "cpu"
