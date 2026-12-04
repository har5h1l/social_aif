"""Finite prospective information for explicitly declared targets and records."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class InformationResult:
    world_parameter: float
    world_state_given_parameter: float
    expert_parameter_given_world: float
    expert_state_given_world_parameter: float
    total: float
    chain_residual: float
    score: float


def prospective_information(
    joint: NDArray[np.float64],
    *,
    world_parameter: Sequence[int] = (),
    world_state: Sequence[int] = (),
    expert_parameter: Sequence[int] = (),
    expert_state: Sequence[int] = (),
    observation: Sequence[int],
    cost: float = 0.0,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> InformationResult:
    """Decompose a normalized joint law in nats, in world-first order.

    Axes must partition the array; marginalize unscored latent variables first.
    Normalization tolerance is 1e-10 absolute. No probability floor is used.
    """
    p = np.asarray(joint, dtype=np.float64)
    groups = [
        tuple(x)
        for x in (world_parameter, world_state, expert_parameter, expert_state, observation)
    ]
    axes = sum(groups, ())
    if p.ndim == 0 or any(n == 0 for n in p.shape) or not groups[-1]:
        raise ValueError("joint must have nonempty dimensions and observation axes")
    if any(not isinstance(a, (int, np.integer)) or isinstance(a, (bool, np.bool_)) for a in axes):
        raise ValueError("axes must be integers")
    if sorted(axes) != list(range(p.ndim)):
        raise ValueError("target and observation axes must partition the joint")
    if (
        not np.all(np.isfinite(p))
        or np.any(p < 0)
        or not np.isclose(p.sum(), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("joint must be finite, nonnegative and normalized")
    if not np.all(np.isfinite([cost, alpha, beta])) or alpha < 0 or beta < 0:
        raise ValueError("cost and weights must be finite and weights nonnegative")

    def entropy(selected: tuple[int, ...]) -> float:
        omitted = tuple(i for i in range(p.ndim) if i not in selected)
        marginal = p.sum(axis=omitted) if omitted else p
        positive = marginal[marginal > 0]
        return float(-np.sum(positive * np.log(positive)))

    def conditional_info(target: tuple[int, ...], given: tuple[int, ...]) -> float:
        if not target:
            return 0.0
        y = groups[-1]
        return (
            entropy(target + given)
            + entropy(y + given)
            - entropy(given)
            - entropy(target + given + y)
        )

    preceding: tuple[int, ...] = ()
    components = []
    for group in groups[:4]:
        components.append(conditional_info(group, preceding))
        preceding += group
    total = sum(components)
    direct = conditional_info(preceding, ())
    return InformationResult(
        components[0],
        components[1],
        components[2],
        components[3],
        total,
        total - direct,
        float(cost - alpha * sum(components[:2]) - beta * sum(components[2:])),
    )


def logsumexp(values: NDArray[np.float64]) -> float:
    """log(sum(exp(values))) without overflow; -inf for an all -inf input."""
    array = np.asarray(values, dtype=np.float64)
    maximum = float(np.max(array))
    if maximum == -np.inf:
        return maximum
    return maximum + float(np.log(np.exp(array - maximum).sum()))


def entropy(probability: NDArray[np.float64]) -> float:
    """Shannon entropy in nats; zero-probability terms contribute nothing."""
    p = np.asarray(probability, dtype=np.float64)
    positive = p > 0
    return float(-np.sum(p[positive] * np.log(p[positive])))
