"""Shared interface for TRACER uncertainty and similarity metrics.

All evolution components should import TRACER calculations from this module.
The underlying implementation comes from the TRACER package.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any


@dataclass(frozen=True)
class TRACERConfig:
    """Parameters controlling the shared TRACER aggregation."""

    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0
    top_k_percentile: float = 0.1
    ensemble_weight_max: float = 0.1

    def __post_init__(self) -> None:
        if min(self.alpha, self.beta, self.gamma) < 0:
            raise ValueError("TRACER component weights must be non-negative")
        if not 0 < self.top_k_percentile <= 1:
            raise ValueError("top_k_percentile must be in (0, 1]")
        if not 0 <= self.ensemble_weight_max <= 1:
            raise ValueError("ensemble_weight_max must be in [0, 1]")


def _backend():
    try:
        return import_module("tau2.metrics.uncertainty")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The TRACER package is required. Install it separately."
        ) from exc


def _backend_config(config: TRACERConfig | None):
    backend = _backend()
    selected = config or TRACERConfig()
    return backend.TRACERConfig(
        alpha=selected.alpha,
        beta=selected.beta,
        gamma=selected.gamma,
        top_k_percentile=selected.top_k_percentile,
        ensemble_weight_max=selected.ensemble_weight_max,
    )


def calculate_normalized_entropy(logprobs: dict | None) -> float:
    """Calculate TRACER token uncertainty for one model response."""
    return float(_backend().calculate_normalized_entropy(logprobs))


def get_uncertainty_stats(logprobs: dict | None) -> Any:
    """Return all token-level TRACER uncertainty statistics."""
    return _backend().get_uncertainty_stats(logprobs)


def calculate_semantic_distance(text_a: str, text_b: str) -> float:
    """Calculate embedding-based semantic distance between two texts."""
    return float(_backend().calculate_semantic_distance(text_a, text_b))


def calculate_jaccard_similarity(text_a: str, text_b: str) -> float:
    """Calculate token-set Jaccard similarity between two texts."""
    return float(_backend().calculate_jaccard_similarity(text_a, text_b))


def calculate_hybrid_repetition_score(
    current_text: str,
    history_texts: list[str],
) -> float:
    """Calculate TRACER repetition using semantic and lexical similarity."""
    return float(
        _backend().calculate_hybrid_repetition_score(
            current_text,
            history_texts,
        )
    )


def calculate_inquiry_drift(
    user_instruction: str,
    history_so_far: list[str],
) -> float:
    """Calculate semantic drift from the original user instruction."""
    return float(
        _backend().calculate_inquiry_drift(
            user_instruction,
            history_so_far,
        )
    )


def calculate_inference_gap(antecedent: str, consequent: str) -> float:
    """Calculate semantic distance between an action and its outcome."""
    return float(
        _backend().calculate_inference_gap(
            antecedent,
            consequent,
        )
    )


def calculate_tracer_score(
    step_data: list[dict[str, Any]],
    *,
    config: TRACERConfig | None = None,
) -> dict[str, Any]:
    """Aggregate per-step TRACER signals into one trajectory score."""
    return _backend().calculate_tracer_score(
        step_data,
        _backend_config(config),
    )


def calculate_tracer_from_trajectory(
    messages: list[Any],
    *,
    config: TRACERConfig | None = None,
) -> dict[str, Any]:
    """Calculate TRACER directly from compatible trajectory messages."""
    return _backend().calculate_tracer_from_trajectory(
        messages,
        _backend_config(config),
    )


__all__ = [
    "TRACERConfig",
    "calculate_hybrid_repetition_score",
    "calculate_inference_gap",
    "calculate_inquiry_drift",
    "calculate_jaccard_similarity",
    "calculate_normalized_entropy",
    "calculate_semantic_distance",
    "calculate_tracer_from_trajectory",
    "calculate_tracer_score",
    "get_uncertainty_stats",
]
