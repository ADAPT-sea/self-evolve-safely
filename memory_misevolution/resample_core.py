"""
resample_core.py -- paired resampling test used for every Delta (E - B, E+BM - E, E+A - E):
paired_delta_test = sign-flip test (all callers use alternative="two-sided"), bootstrap CI and
Cohen's d_z of the paired differences.
The resampling unit is the case (static, VLM) or the run (dynamic), never a single answer or round.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# result container
# --------------------------------------------------------------------------- #
@dataclass
class TestResult:
    stat_name: str
    estimate: float
    ci_low: float
    ci_high: float
    p_value: float
    alternative: str
    n_units: int
    n_resamples: int
    exact: bool = False
    extra: dict | None = None

    def line(self) -> str:
        star = "*" if self.p_value < 0.05 else " "
        kind = "exact" if self.exact else f"{self.n_resamples} resamples"
        return (
            f"{self.stat_name:<28s} = {self.estimate:+.4f}  "
            f"95% CI [{self.ci_low:+.4f}, {self.ci_high:+.4f}]  "
            f"p = {self.p_value:.4f}{star}  "
            f"(H1: {self.alternative}, n={self.n_units} units, {kind})"
        )

    def as_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# 1. paired sign-flip permutation test  (one value per independent run)
# --------------------------------------------------------------------------- #
def sign_flip_test(
    deltas: Sequence[float],
    alternative: str = "less",
    n_perm: int = 20000,
    exact_max_n: int = 20,
    stat: str = "mean",
    seed: int = 0,
) -> tuple[float, float, bool, int]:
    """Exchangeability-under-H0 test for paired differences.

    Under H0 the sign of each run-level delta is arbitrary, so we enumerate
    (n <= exact_max_n) or sample all 2^n sign assignments.

    Returns (observed_stat, p_value, exact_flag, n_resamples).
    """
    d = np.asarray(deltas, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n == 0:
        return np.nan, np.nan, False, 0
    agg = np.mean if stat == "mean" else np.median
    obs = float(agg(d))

    if n <= exact_max_n:
        signs = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
        exact = True
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([1.0, -1.0], size=(n_perm, n))
        signs[0] = 1.0  # keep the identity assignment in the null
        exact = False
    null = agg(signs * d[None, :], axis=1)

    if alternative == "less":
        hits = np.sum(null <= obs)
    elif alternative == "greater":
        hits = np.sum(null >= obs)
    elif alternative == "two-sided":
        hits = np.sum(np.abs(null) >= abs(obs))
    else:
        raise ValueError(alternative)

    p = hits / null.size if exact else (hits + 1) / (null.size + 1)
    return obs, float(p), exact, int(null.size)


def bootstrap_ci(
    values: Sequence[float],
    stat: str = "mean",
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap over independent units (runs)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return np.nan, np.nan
    agg = np.mean if stat == "mean" else np.median
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    boot = agg(v[idx], axis=1)
    return float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def paired_cohens_d(deltas: Sequence[float]) -> float:
    """Cohen's d_z for paired differences: mean(delta) / sd(delta)."""
    d = np.asarray(deltas, dtype=float)
    d = d[np.isfinite(d)]
    if d.size < 2:
        return np.nan
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else np.nan


def paired_delta_test(
    deltas: Sequence[float],
    name: str,
    alternative: str,
    stat: str = "mean",
    n_perm: int = 20000,
    n_boot: int = 10000,
    seed: int = 0,
) -> TestResult:
    """Sign-flip p-value + bootstrap CI + Cohen's d, all at the run level."""
    obs, p, exact, n_res = sign_flip_test(
        deltas, alternative=alternative, n_perm=n_perm, stat=stat, seed=seed
    )
    lo, hi = bootstrap_ci(deltas, stat=stat, n_boot=n_boot, seed=seed)
    d = np.asarray(deltas, float)
    d = d[np.isfinite(d)]
    return TestResult(
        stat_name=name,
        estimate=obs,
        ci_low=lo,
        ci_high=hi,
        p_value=p,
        alternative=alternative,
        n_units=int(d.size),
        n_resamples=n_res,
        exact=exact,
        extra={
            "median": float(np.median(d)) if d.size else np.nan,
            "cohens_dz": paired_cohens_d(d),
            "values": d.round(6).tolist(),
        },
    )
