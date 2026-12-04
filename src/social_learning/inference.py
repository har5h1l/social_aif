"""Exact Bayesian conditioning over finite hypotheses, in the log domain."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from social_learning.maths import logsumexp


class ImpossibleEvidence(ValueError):
    """The observation has zero probability under every supported hypothesis."""


def condition(
    log_prior: NDArray[np.float64], log_likelihood: NDArray[np.float64]
) -> tuple[NDArray[np.float64], float]:
    """Posterior log masses and log evidence. Zero evidence raises; no probability floor."""
    joint = np.asarray(log_prior, dtype=np.float64) + np.asarray(log_likelihood, dtype=np.float64)
    log_evidence = logsumexp(joint)
    if log_evidence == -math.inf:
        raise ImpossibleEvidence("observation has zero evidence under the current belief")
    return joint - log_evidence, log_evidence
