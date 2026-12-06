"""Formal subsystem interfaces and the end-to-end pipeline (M8).

Gen -> Eval is one-directional for now. No evaluator->generator training loop
until evaluator reliability is established (anti reward-hacking).
"""
from esp_dti.integration.interfaces import (
    BlipPrediction,
    EvalReport,
    GenCandidate,
)

__all__ = ["BlipPrediction", "GenCandidate", "EvalReport"]
