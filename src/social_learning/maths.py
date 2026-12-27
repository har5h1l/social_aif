"""Exact conditioning, entropy and log sums over finite hypotheses, and softmax choice."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class ImpossibleEvidence(ValueError):
    """The observation has zero probability under every hypothesis still held."""


def log(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Natural logarithm with log 0 = -inf and no warning. Nothing is clipped."""
    with np.errstate(divide="ignore"):
        return np.log(values)


def logsumexp(values: NDArray[np.float64]) -> float:
    """log(sum(exp(values))) without overflow; -inf when every value is -inf."""
    maximum = float(np.max(values))
    if maximum == -np.inf:
        return maximum
    return maximum + float(np.log(np.exp(values - maximum).sum()))


def condition(
    log_prior: NDArray[np.float64], log_likelihood: NDArray[np.float64]
) -> tuple[NDArray[np.float64], float]:
    """Log posterior and log evidence. Zero evidence raises; there is no probability floor."""
    joint = log_prior + log_likelihood
    log_evidence = logsumexp(joint)
    if log_evidence == -np.inf:
        raise ImpossibleEvidence("the observation has probability zero under the current belief")
    return joint - log_evidence, log_evidence


def x_log_x(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """x ln x elementwise, with 0 ln 0 = 0."""
    return values * np.log(np.where(values > 0, values, 1.0))


def entropy(probability: NDArray[np.float64]) -> float:
    """Shannon entropy in nats."""
    return float(-x_log_x(np.asarray(probability, dtype=np.float64)).sum())


# ---- Choice ----


def softmax(values: NDArray[np.float64], gamma: float) -> NDArray[np.float64]:
    """Choice probabilities over the last axis; impossible actions (value -inf) get 0."""
    scaled = gamma * (values - values.max(axis=-1, keepdims=True))
    weights = np.exp(scaled)
    return np.asarray(weights / weights.sum(axis=-1, keepdims=True))


def choose(probabilities: NDArray[np.float64], uniform: float) -> int:
    """Turn one uniform number into an action with the given probabilities."""
    cumulative = np.cumsum(probabilities)
    return int(np.searchsorted(cumulative, uniform * cumulative[-1], side="right"))


def best_action(values: NDArray[np.float64]) -> NDArray[np.int64]:
    """The best action over the last axis; equal ones (to 1e-10) go to the first in action order."""
    return np.asarray(np.argmax(values >= values.max(axis=-1, keepdims=True) - 1e-10, axis=-1))
