"""Preference learning: preferences c = (w, kappa), regimes and the expert's choice law.

Each episode puts red at depth d_r and blue at depth d_b of two corridors. With slip
probability 1 - rho per move, reaching depth d takes s * d steps on average (s = 1 / rho).
Option values:

    U_red = w - kappa * s * d_r,   U_blue = (1 - w) - kappa * s * d_b,   U_stay = 0.

These values assume the agent keeps going until it arrives, so configs must make running out of
steps negligible (``truncation_probability`` at most ``TRUNCATION_LIMIT``).

The expert chooses an option with probability softmax(gamma * U) (``[expert] rule =
"preference"``, the default); the nearest-food expert (``rule = "nearest_food"``) lies outside
this family on purpose. The learner explains the
expert with an ``ExpertModel`` (assumed rho, gamma, observation mode and modeled noise):
``dynamics_equal`` assumes its own rho; ``dynamics_given`` is given the expert's rho. The learner's
own preference C_F is separate and never changed by what it infers.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import product
from math import comb

import numpy as np
from numpy.typing import NDArray

from social_learning.control import expected_information_gain
from social_learning.inference import condition
from social_learning.maths import entropy

OPTIONS = ("red", "blue", "stay")
TRUNCATION_LIMIT = 1e-3


@dataclass(frozen=True)
class Layout:
    red_depth: int
    blue_depth: int

    @property
    def depths(self) -> NDArray[np.float64]:
        return np.array([self.red_depth, self.blue_depth, 0.0])


def layouts(max_depth: int = 5) -> tuple[Layout, ...]:
    depths = range(1, max_depth + 1)
    return tuple(Layout(red, blue) for red, blue in product(depths, depths))


@dataclass(frozen=True)
class PreferenceGrid:
    """Grid over w in [0, 1] and kappa in [0, kappa_max]; ``points`` has shape (G, 2)."""

    resolution: int = 101
    kappa_max: float = 0.5

    @cached_property
    def w(self) -> NDArray[np.float64]:
        return np.linspace(0.0, 1.0, self.resolution)

    @cached_property
    def kappa(self) -> NDArray[np.float64]:
        return np.linspace(0.0, self.kappa_max, self.resolution)

    @cached_property
    def points(self) -> NDArray[np.float64]:
        w, kappa = np.meshgrid(self.w, self.kappa, indexing="ij")
        return np.stack((w.ravel(), kappa.ravel()), axis=1)

    def uniform_prior(self) -> NDArray[np.float64]:
        return np.full(len(self.points), -np.log(len(self.points)))


def option_utilities(
    preferences: NDArray[np.float64], layout: Layout, rho: float
) -> NDArray[np.float64]:
    """U for red, blue, stay; ``preferences`` has shape (..., 2)."""
    c = np.asarray(preferences, dtype=np.float64)
    w, kappa = c[..., 0], c[..., 1]
    s = 1.0 / rho
    return np.stack(
        (
            w - kappa * s * layout.red_depth,
            (1 - w) - kappa * s * layout.blue_depth,
            np.zeros_like(w),
        ),
        axis=-1,
    )


def choice_probabilities(
    preferences: NDArray[np.float64], layout: Layout, rho: float, gamma: float
) -> NDArray[np.float64]:
    """softmax(gamma * U) over red, blue, stay."""
    scores = gamma * option_utilities(preferences, layout, rho)
    scores -= scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    return weights / weights.sum(axis=-1, keepdims=True)


def regimes(preferences: NDArray[np.float64], layout: Layout, rho: float) -> NDArray[np.int64]:
    """0 red, 1 blue, 2 stay: the option a deterministic agent with these preferences takes."""
    return np.asarray(np.argmax(option_utilities(preferences, layout, rho), axis=-1))


def arrival_probability(depth: int, rho: float, steps: int) -> float:
    """P(at least ``depth`` successful moves in ``steps`` attempts) = P(Binomial(steps, rho) >= d)."""
    if depth == 0:
        return 1.0
    return float(
        sum(comb(steps, k) * rho**k * (1 - rho) ** (steps - k) for k in range(depth, steps + 1))
    )


def truncation_probability(depth: int, rho: float, steps: int) -> float:
    """P(fewer than ``depth`` successful moves in ``steps`` attempts)."""
    return 1.0 - arrival_probability(depth, rho, steps)


@dataclass(frozen=True)
class ExpertModel:
    """What a learner assumes about how the expert acts and how it is observed."""

    rho: float = 1.0
    gamma: float = 10.0
    noise: float = 0.0

    def likelihood(self, grid: PreferenceGrid, layout: Layout) -> NDArray[np.float64]:
        """P(observation | c), shape (G, 3).

        The record is the expert's first move: toward red, toward blue, or still at the hub (a
        stay choice or a slipped move).
        noise: the observation is replaced by one of the other two with probability ``noise``.
        """
        return self.probabilities(grid.points, layout)

    def probabilities(
        self, preferences: NDArray[np.float64], layout: Layout
    ) -> NDArray[np.float64]:
        """P(observation | c) for preferences of shape (P, 2); see ``likelihood``."""
        choice = choice_probabilities(preferences, layout, self.rho, self.gamma)
        return record_probabilities(choice, self.rho, self.noise)


def record_probabilities(
    choice: NDArray[np.float64], rho: float, noise: float
) -> NDArray[np.float64]:
    """P(record) from option probabilities of shape (P, 3): the first move toward red, toward
    blue, or still at the hub (a stay choice or a slipped move), then channel noise."""
    moved = choice[:, :2] * rho
    table = np.column_stack((moved, 1.0 - moved.sum(axis=1)))
    return (1 - noise) * table + noise * (1 - table) / 2


def nearest_food_choice(layout: Layout) -> NDArray[np.float64]:
    """Option probabilities of the nearest-food expert (structural mismatch): the food closer
    to the hub whatever its colour, half and half at equal depths, never stay. No (w, kappa) of
    the preference family gives this law in every layout."""
    if layout.red_depth == layout.blue_depth:
        return np.array([0.5, 0.5, 0.0])
    return np.array([1.0, 0.0, 0.0] if layout.red_depth < layout.blue_depth else [0.0, 1.0, 0.0])


def condition_on_expert(
    log_mass: NDArray[np.float64],
    grid: PreferenceGrid,
    layout: Layout,
    model: ExpertModel,
    observed: int,
) -> tuple[NDArray[np.float64], float]:
    """Posterior over the grid after one observation of the expert, and its log evidence."""
    with np.errstate(divide="ignore"):
        log_likelihood = np.log(model.likelihood(grid, layout)[:, observed])
    return condition(log_mass, log_likelihood)


def watch_information(
    log_mass: NDArray[np.float64], grid: PreferenceGrid, layout: Layout, model: ExpertModel
) -> float:
    """Expected information gain about c from observing the expert in this layout (nats)."""
    return expected_information_gain(np.exp(log_mass), model.likelihood(grid, layout))


def posterior_mean(log_mass: NDArray[np.float64], grid: PreferenceGrid) -> NDArray[np.float64]:
    return np.exp(log_mass) @ grid.points


def regime_masses(
    log_mass: NDArray[np.float64], grid: PreferenceGrid, layout: Layout, rho: float
) -> NDArray[np.float64]:
    """Posterior mass on the red, blue and stay regimes of this layout."""
    return np.bincount(regimes(grid.points, layout, rho), weights=np.exp(log_mass), minlength=3)


def summarize(log_mass: NDArray[np.float64], grid: PreferenceGrid) -> dict[str, float]:
    probability = np.exp(log_mass)
    mean = probability @ grid.points
    variance = probability @ (grid.points - mean) ** 2
    return {
        "mean_w": float(mean[0]),
        "mean_kappa": float(mean[1]),
        "sd_w": float(np.sqrt(variance[0])),
        "sd_kappa": float(np.sqrt(variance[1])),
        "entropy": entropy(probability),
    }
