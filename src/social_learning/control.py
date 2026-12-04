"""Action selection and expected information gain shared by every learner.

Learners choose the action with the highest value. Ties (equal within ``TIE_TOLERANCE``) are
broken at random from the learner's own named tie stream, so every agent in a run sees the same
tie draws. Information values are in nats.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from social_learning.maths import entropy

TIE_TOLERANCE = 1e-6


def tied_best(values: Sequence[float] | NDArray[np.float64]) -> NDArray[np.int64]:
    """Indices whose value is within TIE_TOLERANCE of the maximum (float32 planners use this)."""
    array = np.asarray(values, dtype=np.float64)
    best = float(np.max(array))
    return np.flatnonzero(array >= best - TIE_TOLERANCE * max(1.0, abs(best)))


def select_action(
    values: Sequence[float] | NDArray[np.float64], tie_rng: np.random.Generator
) -> int:
    """Highest-value action; ties broken by one draw from the tie stream (drawn every call)."""
    candidates = tied_best(values)
    draw = float(tie_rng.random())
    return int(candidates[min(int(draw * len(candidates)), len(candidates) - 1)])


def expected_information_gain(prior: NDArray[np.float64], likelihood: NDArray[np.float64]) -> float:
    """EIG = H[sum_h q(h) p(o|h)] - sum_h q(h) H[p(o|h)] for prior (H,) and likelihood (H, O)."""
    q = np.asarray(prior, dtype=np.float64)
    table = np.asarray(likelihood, dtype=np.float64)
    predictive = q @ table
    with np.errstate(divide="ignore", invalid="ignore"):
        row_entropy = -np.sum(np.where(table > 0, table * np.log(table), 0.0), axis=1)
    return float(entropy(predictive) - q @ row_entropy)
