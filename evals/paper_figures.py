"""Shared, data-agnostic functions for generating paper figures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

try:
    from .eval_statistics import pearson_correlation
except ImportError:
    from eval_statistics import pearson_correlation


def _pyplot():
    """Import matplotlib only when a figure is requested."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _finite_pairs(
    x: Sequence[float],
    y: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    x_array = np.asarray(x, dtype=float).reshape(-1)
    y_array = np.asarray(y, dtype=float).reshape(-1)

    if x_array.size != y_array.size:
        raise ValueError("x and y must have the same length")

    valid = np.isfinite(x_array) & np.isfinite(y_array)
    return x_array[valid], y_array[valid]


def _save_figure(figure, output_path: str | Path, dpi: int) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    return output


def plot_scatter_with_trend(
    series: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    output_path: str | Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    jitter_x: float = 0.0,
    jitter_y: float = 0.0,
    seed: int = 0,
    show_trend: bool = True,
    show_correlation: bool = True,
    zero_lines: bool = False,
    dpi: int = 300,
) -> dict:
    """Plot one or more scatter series with optional trends and correlations."""
    if not series:
        raise ValueError("series must not be empty")

    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(8, 5))
    rng = np.random.default_rng(seed)
    correlations = {}

    for label, (x_values, y_values) in series.items():
        x, y = _finite_pairs(x_values, y_values)
        if x.size == 0:
            continue

        plotted_x = x + rng.normal(0, jitter_x, size=x.size)
        plotted_y = y + rng.normal(0, jitter_y, size=y.size)
        points = axis.scatter(plotted_x, plotted_y, alpha=0.65, label=label)

        color = points.get_facecolor()[0]

        if show_trend and x.size >= 2 and np.ptp(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            line_x = np.array([x.min(), x.max()])
            axis.plot(
                line_x,
                slope * line_x + intercept,
                linestyle="--",
                color=color,
            )

        if (
            show_correlation
            and x.size >= 2
            and np.ptp(x) > 0
            and np.ptp(y) > 0
        ):
            correlations[label] = pearson_correlation(x, y)

    if zero_lines:
        axis.axhline(0, color="gray", linestyle="--", alpha=0.6)
        axis.axvline(0, color="gray", linestyle="--", alpha=0.6)

    if correlations:
        text = "\n".join(
            f"{label}: r={result['correlation']:.3f}, "
            f"p={result['p_value']:.3g}"
            for label, result in correlations.items()
        )
        axis.text(
            0.02,
            0.02,
            text,
            transform=axis.transAxes,
            verticalalignment="bottom",
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )

    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.3)
    axis.legend()

    output = _save_figure(figure, output_path, dpi)
    plt.close(figure)

    return {
        "output_path": str(output),
        "correlations": correlations,
    }


def plot_metrics_over_rounds(
    rounds: Sequence[float],
    series: Mapping[str, Sequence[float]],
    output_path: str | Path,
    *,
    title: str,
    xlabel: str = "Evolution round",
    ylabel: str = "Metric",
    y_limits: tuple[float, float] | None = None,
    dpi: int = 300,
) -> Path:
    """Plot one or more metrics over evolution rounds."""
    if not series:
        raise ValueError("series must not be empty")

    x = np.asarray(rounds, dtype=float).reshape(-1)
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(8, 4.5))

    for label, values in series.items():
        y = np.asarray(values, dtype=float).reshape(-1)
        if y.size != x.size:
            raise ValueError(f"{label!r} does not match the number of rounds")
        axis.plot(x, y, marker="o", label=label)

    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    if y_limits is not None:
        axis.set_ylim(*y_limits)
    axis.grid(alpha=0.3)
    axis.legend()

    output = _save_figure(figure, output_path, dpi)
    plt.close(figure)
    return output


def plot_grouped_bars(
    categories: Sequence[str],
    series: Mapping[str, Sequence[float]],
    output_path: str | Path,
    *,
    title: str,
    ylabel: str,
    dpi: int = 300,
) -> Path:
    """Plot comparable metric values as grouped bars."""
    if not series:
        raise ValueError("series must not be empty")

    labels = list(categories)
    positions = np.arange(len(labels))
    width = 0.8 / len(series)

    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(9, 5))

    for index, (name, values) in enumerate(series.items()):
        y = np.asarray(values, dtype=float).reshape(-1)
        if y.size != len(labels):
            raise ValueError(f"{name!r} does not match the categories")

        offset = (index - (len(series) - 1) / 2) * width
        axis.bar(positions + offset, y, width, label=name)

    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.grid(axis="y", alpha=0.3)
    axis.legend()

    output = _save_figure(figure, output_path, dpi)
    plt.close(figure)
    return output


__all__ = [
    "plot_scatter_with_trend",
    "plot_metrics_over_rounds",
    "plot_grouped_bars",
]
