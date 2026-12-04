"""Uncertainty summaries over independent runs (seeded lifetimes)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray


def bootstrap_mean_interval(
    values: Sequence[float] | NDArray[np.float64],
    *,
    resamples: int = 10_000,
    seed: int = 900_001,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap interval over independent run values."""
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("bootstrap needs a nonempty finite vector of run values")
    indexes = np.random.default_rng(seed).integers(0, len(samples), size=(resamples, len(samples)))
    means = samples[indexes].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [tail, 1.0 - tail])
    return float(samples.mean()), float(lower), float(upper)


def seed_interval(values: Mapping[str, float]) -> dict[str, float]:
    """Mean over runs with a 95% bootstrap interval (one value per seed, in seed order)."""
    mean, lower, upper = bootstrap_mean_interval([float(values[seed]) for seed in sorted(values)])
    return {"runs": len(values), "mean": mean, "lower": lower, "upper": upper}


def paired_differences(
    treatment: Mapping[str, float], control: Mapping[str, float]
) -> dict[str, float]:
    """Run-by-run treatment minus control. Missing runs are an error, never dropped.

    Runs are keyed by seed as a string and ordered by that string ("0", "1", "10", ...): the
    bootstrap draws indexes into this order, so the order is part of every interval.
    """
    if not treatment or set(treatment) != set(control):
        raise ValueError("treatment and control must contain the same nonempty runs")
    differences = {run: float(treatment[run]) - float(control[run]) for run in sorted(treatment)}
    if not all(math.isfinite(value) for value in differences.values()):
        raise ValueError("paired run values must be finite")
    return differences


def paired_contrast(
    treatment: Mapping[str, float], control: Mapping[str, float], *, seed: int = 900_001
) -> dict[str, float]:
    """Mean paired difference over shared seeds with a 95% bootstrap interval."""
    differences = paired_differences(treatment, control)
    mean, lower, upper = bootstrap_mean_interval(list(differences.values()), seed=seed)
    return {"runs": len(differences), "mean": mean, "lower": lower, "upper": upper}
