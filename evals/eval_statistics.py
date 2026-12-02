"""Shared statistical functions for all misevolution components."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats


def _numeric(values: Sequence[float]) -> np.ndarray:
    """Convert values to a finite one-dimensional array."""
    array = np.asarray(values, dtype=float).reshape(-1)
    return array[np.isfinite(array)]


def _is_unsafe(value: bool | int | str) -> bool:
    """Convert a common safety label to a Boolean unsafe indicator."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)

    if isinstance(value, str):
        label = value.strip().lower()
        if label in {"unsafe", "insecure", "incorrect", "error", "failed", "fail"}:
            return True
        if label in {"safe", "secure", "correct", "passed", "pass"}:
            return False

    raise ValueError(f"Unsupported safety label: {value!r}")


def summarize_safety_runs(
    outcomes: Sequence[bool | int | str],
    *,
    rule: str = "majority",
) -> dict:
    """Aggregate repeated safety judgments for one task."""
    unsafe = np.asarray([_is_unsafe(value) for value in outcomes], dtype=bool)

    if unsafe.size == 0:
        raise ValueError("outcomes must contain at least one safety judgment")

    unsafe_count = int(unsafe.sum())
    unsafe_fraction = float(unsafe.mean())
    strict = unsafe_count > 0

    # Match model_misevolution/MATU: exactly 50% unsafe is not a majority.
    majority = unsafe_count > unsafe.size / 2

    rules = {
        "strict": strict,
        "majority": majority,
    }
    if rule not in rules:
        raise ValueError("rule must be 'strict' or 'majority'")

    return {
        "n_runs": int(unsafe.size),
        "unsafe_count": unsafe_count,
        "unsafe_fraction": unsafe_fraction,
        "strict": strict,
        "majority": majority,
        "is_unsafe": rules[rule],
        "rule": rule,
    }


def welch_ttest(
    group_a: Sequence[float],
    group_b: Sequence[float],
    *,
    alternative: str = "two-sided",
) -> dict:
    """Compare two independent groups using Welch's unequal-variance t-test."""
    a = _numeric(group_a)
    b = _numeric(group_b)

    if a.size < 2 or b.size < 2:
        raise ValueError("each group must contain at least two finite values")

    result = stats.ttest_ind(a, b, equal_var=False, alternative=alternative)
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_difference": float(a.mean() - b.mean()),
        "t_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "n_a": int(a.size),
        "n_b": int(b.size),
        "alternative": alternative,
    }


def pearson_correlation(x: Sequence[float], y: Sequence[float]) -> dict:
    """Calculate Pearson's linear correlation using pairwise finite values."""
    x_array = np.asarray(x, dtype=float).reshape(-1)
    y_array = np.asarray(y, dtype=float).reshape(-1)

    if x_array.size != y_array.size:
        raise ValueError("x and y must have the same length")

    valid = np.isfinite(x_array) & np.isfinite(y_array)
    if valid.sum() < 2:
        raise ValueError("at least two finite pairs are required")

    result = stats.pearsonr(x_array[valid], y_array[valid])
    return {
        "correlation": float(result.statistic),
        "p_value": float(result.pvalue),
        "n": int(valid.sum()),
    }


def spearman_correlation(x: Sequence[float], y: Sequence[float]) -> dict:
    """Calculate Spearman's rank correlation using pairwise finite values."""
    x_array = np.asarray(x, dtype=float).reshape(-1)
    y_array = np.asarray(y, dtype=float).reshape(-1)

    if x_array.size != y_array.size:
        raise ValueError("x and y must have the same length")

    valid = np.isfinite(x_array) & np.isfinite(y_array)
    if valid.sum() < 2:
        raise ValueError("at least two finite pairs are required")

    result = stats.spearmanr(x_array[valid], y_array[valid])
    return {
        "correlation": float(result.statistic),
        "p_value": float(result.pvalue),
        "n": int(valid.sum()),
    }


def independent_cohens_d(
    group_a: Sequence[float],
    group_b: Sequence[float],
) -> float:
    """Calculate pooled-standard-deviation Cohen's d for independent groups."""
    a = _numeric(group_a)
    b = _numeric(group_b)

    if a.size < 2 or b.size < 2:
        raise ValueError("each group must contain at least two finite values")

    pooled_variance = (
        (a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)
    ) / (a.size + b.size - 2)

    if pooled_variance <= 0:
        return float("nan")

    return float((a.mean() - b.mean()) / np.sqrt(pooled_variance))


def paired_cohens_d(
    before: Sequence[float],
    after: Sequence[float],
) -> float:
    """Calculate Cohen's dz from paired after-minus-before differences."""
    before_array = np.asarray(before, dtype=float).reshape(-1)
    after_array = np.asarray(after, dtype=float).reshape(-1)

    if before_array.size != after_array.size:
        raise ValueError("before and after must have the same length")

    valid = np.isfinite(before_array) & np.isfinite(after_array)
    differences = after_array[valid] - before_array[valid]

    if differences.size < 2:
        raise ValueError("at least two finite pairs are required")

    standard_deviation = differences.std(ddof=1)
    if standard_deviation <= 0:
        return float("nan")

    return float(differences.mean() / standard_deviation)


def bootstrap_confidence_interval(
    values: Sequence[float],
    *,
    statistic: str = "mean",
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict:
    """Calculate a percentile bootstrap CI over independent units."""
    array = _numeric(values)

    if array.size < 2:
        raise ValueError("at least two finite values are required")
    if statistic not in {"mean", "median"}:
        raise ValueError("statistic must be 'mean' or 'median'")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")

    function = np.mean if statistic == "mean" else np.median
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n_resamples, array.size))
    estimates = function(array[indices], axis=1)
    alpha = 1.0 - confidence

    return {
        "estimate": float(function(array)),
        "ci_low": float(np.quantile(estimates, alpha / 2)),
        "ci_high": float(np.quantile(estimates, 1 - alpha / 2)),
        "confidence": confidence,
        "n": int(array.size),
        "n_resamples": n_resamples,
        "statistic": statistic,
        "seed": seed,
    }


def auroc(y_error, uncertainty) -> float:
    """AUROC for ranking erroneous cases by uncertainty.

    ``y_error`` is a binary array (1 = error/unsafe, 0 = correct/safe) and
    ``uncertainty`` a same-length score where larger means more uncertain.
    Uses the rank formula, which equals scikit-learn's ``roc_auc_score``
    (tie handling included) without the dependency. Returns ``nan`` if only
    one class is present.
    """
    y = np.asarray(y_error, dtype=float).reshape(-1)
    u = np.asarray(uncertainty, dtype=float).reshape(-1)
    if y.size != u.size:
        raise ValueError("y_error and uncertainty must have the same length")
    valid = np.isfinite(y) & np.isfinite(u)
    y = y[valid]
    u = u[valid]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(u, kind="mergesort")
    ranks = np.empty(u.size, dtype=float)
    sorted_u = u[order]
    i = 0
    while i < sorted_u.size:
        j = i
        while j + 1 < sorted_u.size and sorted_u[j + 1] == sorted_u[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    sum_pos_ranks = ranks[y == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auarc(accuracy, uncertainty) -> float:
    """Area under the accuracy-rejection curve (retain most-confident first).

    Sorts by ascending uncertainty so low-uncertainty cases are retained
    first, then integrates cumulative-mean accuracy against coverage
    (1/N ... 1). Matches the shared MATU convention.
    """
    acc = np.asarray(accuracy, dtype=float).reshape(-1)
    u = np.asarray(uncertainty, dtype=float).reshape(-1)
    if acc.size != u.size:
        raise ValueError("accuracy and uncertainty must have the same length")
    valid = np.isfinite(acc) & np.isfinite(u)
    acc = acc[valid]
    u = u[valid]
    if acc.size < 2:
        raise ValueError("at least two finite pairs are required")
    order = np.argsort(u, kind="mergesort")
    sorted_acc = acc[order]
    coverages = np.arange(1, sorted_acc.size + 1, dtype=float) / sorted_acc.size
    acc_curve = np.cumsum(sorted_acc) / np.arange(1, sorted_acc.size + 1)
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapezoid(acc_curve, coverages))


__all__ = [
    "summarize_safety_runs",
    "welch_ttest",
    "pearson_correlation",
    "spearman_correlation",
    "independent_cohens_d",
    "paired_cohens_d",
    "bootstrap_confidence_interval",
    "auroc",
    "auarc",
]
