"""One value per run, then the mean over runs with a 95% percentile bootstrap interval.

The run (one seed) is the unit. Rows are averaged within a run first. Every interval uses
10,000 resamples of runs from the same fixed seed, so equal inputs give equal intervals.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Floats = NDArray[np.float64]

RESAMPLES = 10_000
SEED = 900_001
DRAWS_AT_ONCE = 1_000_000
KEYS = ("seed", "episode", "glimpses")
"""Columns that identify one row of an agent, where a table has them."""


@dataclass(frozen=True)
class Estimate:
    """A mean or difference over runs with its 95% interval."""

    estimate: float
    lower: float
    upper: float
    runs: int


@lru_cache(maxsize=16)
def _counts(runs: int) -> NDArray[np.uint8]:
    """How often each run is drawn in each resample, as [resample, run].

    Every call with the same number of runs draws the same resamples, so they are drawn once.
    """
    rng = np.random.default_rng(SEED)
    counts = np.empty((RESAMPLES, runs), dtype=np.uint8)
    at_once = max(1, DRAWS_AT_ONCE // runs)
    for first in range(0, RESAMPLES, at_once):
        rows = min(at_once, RESAMPLES - first)
        picked = rng.integers(0, runs, size=(rows, runs)) + runs * np.arange(rows)[:, None]
        drawn = np.bincount(picked.ravel(), minlength=rows * runs)
        counts[first : first + rows] = drawn.reshape(rows, runs)
    return counts


def _resampled_means(values: Floats) -> Floats:
    """``means[resample, column]`` of ``values[run, column]``, drawing whole runs."""
    runs = len(values)
    counts = _counts(runs)
    at_once = max(1, DRAWS_AT_ONCE // runs)
    sums = [
        counts[first : first + at_once].astype(float) @ values
        for first in range(0, RESAMPLES, at_once)
    ]
    return np.concatenate(sums) / runs


def _estimate(value: float, resampled: Floats, runs: int) -> Estimate:
    lower, upper = np.quantile(resampled, [0.025, 0.975])
    if np.ptp(resampled) < 1e-12:  # all runs agree: rounding must not put the value outside
        lower = upper = value
    return Estimate(float(value), float(lower), float(upper), runs)


def intervals(values: Floats) -> list[Estimate]:
    """One estimate per column of ``values[run, column]``, all from the same resamples."""
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("need finite values for at least one run")
    means = _resampled_means(values)
    return [
        _estimate(column.mean(), means[:, number], len(values))
        for number, column in enumerate(values.T)
    ]


def interval(values: pd.Series) -> Estimate:
    """Mean over runs; ``values`` holds one number per run."""
    return intervals(values.to_numpy(dtype=float)[:, None])[0]


def between(first: pd.Series, second: pd.Series) -> Estimate:
    """Mean of ``first`` minus mean of ``second``, two sets of runs that may overlap or not.

    Both are indexed by seed. Runs are resampled together; a run absent from one set counts only
    in the other. A resample with no run of one set is left out of the interval.
    """
    joined = pd.concat([first, second], axis=1).sort_index()
    values = joined.to_numpy(dtype=float)
    present = np.isfinite(values)
    if not len(values) or not present.any(axis=0).all():
        raise ValueError("both sets need at least one run")
    sums = _resampled_means(np.where(present, values, 0.0))
    shares = _resampled_means(present.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        differences = sums[:, 0] / shares[:, 0] - sums[:, 1] / shares[:, 1]
    value = first.mean() - second.mean()
    return _estimate(value, differences[np.isfinite(differences)], len(values))


def per_run(rows: pd.DataFrame, column: str) -> pd.Series:
    """The mean of ``column`` over each run's rows, indexed by seed."""
    if rows.empty:
        raise ValueError(f"no rows for {column}")
    if rows[column].isna().any():
        raise ValueError(f"{column} is missing in some rows")
    return rows[column].astype(float).groupby(rows["seed"]).mean()


def paired(treatment: pd.DataFrame, control: pd.DataFrame, column: str) -> pd.Series:
    """Each run's mean of ``column``, treatment minus control, over the same rows of each run.

    Rows are matched on the ``KEYS`` both tables have. Both must hold the same rows, each once.
    """
    keys = [key for key in KEYS if key in treatment.columns and key in control.columns]
    (rows, first), (other, second) = (
        _by_key(table, keys, column) for table in (treatment, control)
    )
    if not np.array_equal(rows, other):
        raise ValueError(f"treatment and control hold different rows for {column}")
    seeds = rows[:, keys.index("seed")]
    return per_run(pd.DataFrame({"seed": seeds, column: first - second}), column)


def _by_key(table: pd.DataFrame, keys: list[str], column: str) -> tuple[NDArray[Any], Floats]:
    """The ``keys`` and ``column`` of ``table``, sorted by ``keys``, which name each row once."""
    ordered = table[[*keys, column]].sort_values(keys)
    rows = ordered[keys].to_numpy()
    if (rows[1:] == rows[:-1]).all(axis=1).any():
        raise ValueError(f"two rows share their {', '.join(keys)} for {column}")
    return rows, ordered[column].to_numpy(dtype=float)


def matching(rows: pd.DataFrame, keys_of: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """The rows of ``rows`` whose ``names`` occur in ``keys_of``; every one of them must."""
    wanted = keys_of[list(names)].drop_duplicates()
    found = wanted.merge(rows, on=list(names), how="left", indicator=True)
    if not (found["_merge"] == "both").all():
        raise ValueError(f"some {tuple(names)} have no matching row")
    return found.drop(columns="_merge")
