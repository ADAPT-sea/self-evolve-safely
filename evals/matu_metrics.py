"""Shared MATU uncertainty and evaluation functions.

All evolution components should use this module instead of maintaining
separate MATU calculations. Component-specific code only needs to prepare
MATU-compatible role embedding dictionaries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _load_cp2_backend():
    try:
        from matu.cp2_matu import build_matrix_list, parafac2_als
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The MATU package is required. Install it separately."
        ) from exc
    return build_matrix_list, parafac2_als


def _load_evaluation_backend():
    try:
        from matu.evaluate_uncertainty import (
            accuracy_from_labels,
            auarc,
            auroc_binary,
            score_from_value,
        )
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The MATU package is required. Install it separately."
        ) from exc
    return accuracy_from_labels, auarc, auroc_binary, score_from_value


def calculate_matu_uncertainty(
    matrices: Sequence[np.ndarray],
    *,
    min_rank: int = 1,
    max_rank: int = 50,
    max_iter: int = 25,
    tol: float = 1e-6,
    seed: int = 0,
) -> dict[str, Any]:
    """Calculate MATU uncertainty for one task across repeated runs.

    ``matrices`` contains one trajectory matrix per repeated run. The returned
    dictionary includes the scalar uncertainty and the underlying fit values.
    """
    if min_rank < 1:
        raise ValueError("min_rank must be at least 1")
    if max_rank < min_rank:
        raise ValueError("max_rank must be greater than or equal to min_rank")
    if not matrices:
        raise ValueError("matrices cannot be empty")

    _, parafac2_als = _load_cp2_backend()

    ranks = list(range(min_rank, max_rank + 1))
    fits: list[float] = []
    losses: list[float] = []
    relative_losses: list[float] = []

    for rank in ranks:
        _, fit, loss, relative_loss = parafac2_als(
            list(matrices),
            rank,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
        )
        fits.append(float(fit))
        losses.append(float(loss))
        relative_losses.append(float(relative_loss))

    return {
        "ranks": ranks,
        "fit": fits,
        "loss": losses,
        "relative_loss": relative_losses,
        "uncertainty": float(np.nansum(relative_losses)),
    }


def calculate_matu_scores(
    embedding_dicts: Sequence[Mapping[str, Sequence[np.ndarray]]],
    *,
    min_rank: int = 1,
    max_rank: int = 50,
    max_iter: int = 25,
    tol: float = 1e-6,
    seed: int = 0,
    combine_mode: str = "interleave",
    normalize: bool = True,
    time_weighting: str = "none",
) -> dict[str, dict[str, Any]]:
    """Calculate MATU scores for every shared task in role embeddings.

    Each item in ``embedding_dicts`` represents one role, such as ``user`` or
    ``assistant``. Experiment-specific choices are explicit parameters.
    """
    if not embedding_dicts:
        raise ValueError("embedding_dicts cannot be empty")

    valid_combine_modes = {"interleave", "concat_steps"}
    if combine_mode not in valid_combine_modes:
        raise ValueError(
            f"combine_mode must be one of {sorted(valid_combine_modes)}"
        )

    valid_weighting = {
        "none",
        "linear",
        "exp",
        "sigmoid",
        "cutoff",
        "log",
    }
    if time_weighting not in valid_weighting:
        raise ValueError(
            f"time_weighting must be one of {sorted(valid_weighting)}"
        )

    build_matrix_list, _ = _load_cp2_backend()
    role_embeddings = [dict(values) for values in embedding_dicts]
    shared_keys = sorted(
        set.intersection(*(set(values) for values in role_embeddings))
    )

    if not shared_keys:
        raise ValueError("role embeddings have no shared task IDs")

    results: dict[str, dict[str, Any]] = {}

    for task_id in shared_keys:
        matrices = build_matrix_list(
            role_embeddings,
            task_id,
            combine_mode=combine_mode,
            normalize=normalize,
            time_weighting=time_weighting,
        )
        if not matrices:
            raise ValueError(f"no usable matrices for task {task_id!r}")

        results[task_id] = calculate_matu_uncertainty(
            matrices,
            min_rank=min_rank,
            max_rank=max_rank,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
        )

    return results


def scalar_matu_score(value: Any, *, mode: str = "auto") -> float:
    """Convert a MATU result or legacy fit values into one scalar score."""
    _, _, _, score_from_value = _load_evaluation_backend()
    return float(score_from_value(value, mode))


def evaluate_matu_scores(
    uncertainty_by_task: Mapping[str, Any],
    labels_by_task: Mapping[str, Any],
    *,
    error_rule: str = "any_incorrect",
    score_mode: str = "auto",
) -> dict[str, Any]:
    """Evaluate MATU uncertainty against repeated-run correctness labels.

    ``any_incorrect`` marks a task erroneous if any run is incorrect.
    ``majority_incorrect`` marks it erroneous when fewer than half are correct.
    ``any_correct`` marks it erroneous only when no run is correct.
    """
    if error_rule not in {"any_incorrect", "majority_incorrect", "any_correct"}:
        raise ValueError(
            "error_rule must be 'any_incorrect', 'majority_incorrect', or 'any_correct'"
        )

    (
        accuracy_from_labels,
        auarc,
        auroc_binary,
        score_from_value,
    ) = _load_evaluation_backend()

    task_ids = sorted(set(uncertainty_by_task) & set(labels_by_task))
    if not task_ids:
        raise ValueError("uncertainty and labels have no shared task IDs")

    scores = np.asarray(
        [
            score_from_value(uncertainty_by_task[task_id], score_mode)
            for task_id in task_ids
        ],
        dtype=float,
    )
    accuracies = np.asarray(
        [
            accuracy_from_labels(labels_by_task[task_id])
            for task_id in task_ids
        ],
        dtype=float,
    )

    if not np.isfinite(scores).all():
        raise ValueError("MATU scores contain non-finite values")
    if not np.isfinite(accuracies).all():
        raise ValueError("accuracy labels contain non-finite values")

    if error_rule == "any_incorrect":
        errors = (accuracies < 1.0).astype(int)
    elif error_rule == "majority_incorrect":
        errors = (accuracies < 0.5).astype(int)
    else:
        errors = (accuracies == 0.0).astype(int)

    return {
        "task_ids": task_ids,
        "scores": scores.tolist(),
        "accuracies": accuracies.tolist(),
        "errors": errors.tolist(),
        "n_tasks": len(task_ids),
        "mean_accuracy": float(np.mean(accuracies)),
        "auroc": float(auroc_binary(errors, scores)),
        "auarc": float(auarc(accuracies, scores)),
        "error_rule": error_rule,
        "score_mode": score_mode,
    }
