"""Episodes drawn from the reference and replayed through a library learner beside it."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from social_learning.env import NO_CUE, RED, ForagingEnv, Layout, layouts
from social_learning.expert_model import Assumptions
from social_learning.model import Traits, forager_model
from social_learning.social import SocialBelief, SocialLearner
from tests.references import grid

ME = Traits(accuracy=1 / 6, horizon=9, gamma=25.0)
EXPERT = Traits(accuracy=0.7, horizon=9, gamma=25.0)

HYPOTHESES = tuple((x, m, w) for w in grid.FOODS for x in grid.MAPS for m in grid.MAPS)
"""The reference's hypotheses in the order of the library's arrays of length 72."""


def cells_of(layout: Layout) -> tuple[tuple[int, int], ...]:
    return tuple(grid.CELLS[cell] for cell in layout)


def some_layouts(count: int, seed: int) -> list[Layout]:
    rng = np.random.default_rng(seed)
    every = layouts()
    return [every[i] for i in rng.choice(len(every), size=count, replace=False)]


def path(source, target):
    """Actions of a shortest path between two cells."""
    actions, cell = [], source
    while cell != target:
        action = next(
            a
            for a in grid.MOVES
            if grid.shifted(cell, a) in grid.CELLS
            and grid.distances(grid.shifted(cell, a))[target] < grid.distances(cell)[target]
        )
        actions.append(action)
        cell = grid.shifted(cell, action)
    return actions


def draw_world(rng: np.random.Generator, accuracy: float = 0.7) -> tuple[int, int, int]:
    """(true map, expert's cue, what the expert wants), as indices."""
    contents = int(rng.integers(6))
    others = [m for m in range(6) if m != contents]
    expert_cue = contents if rng.random() < accuracy else int(rng.choice(others))
    return contents, expert_cue, int(rng.integers(2))


def expert_walk(
    layout: Layout,
    world: tuple[int, int, int],
    rng: np.random.Generator,
    accuracy: float = 0.7,
    horizon: int = 9,
) -> list[str]:
    """Nine actions of the reference's softmax expert."""
    cells = cells_of(layout)
    hypothesis = (grid.MAPS[world[0]], grid.MAPS[world[1]], grid.FOODS[world[2]])
    cell, visited, done, actions = grid.START, frozenset(), False, []
    for t in range(9):
        policy = grid.expert_policy(cells, hypothesis, cell, visited, done, t, accuracy, horizon)
        names = list(policy)
        probabilities = np.array([policy[a] for a in names])
        action = str(rng.choice(names, p=probabilities / probabilities.sum()))
        if action == "eat":
            done = done or grid.holds(cells, hypothesis[0], cell) == hypothesis[2]
        cell = grid.move(cell, action)
        if cell in cells:
            visited = visited | {cell}
        actions.append(action)
    return actions


def make_learner(
    layout: Layout,
    preference: str = "inferred",
    accuracy: float = 0.7,
    horizon: int = 9,
    expert_horizon: int = 9,
    unexplained: float = 0.01,
    social_curiosity: bool = True,
    foresee: bool = True,
    actual_accuracy: float | None = None,
) -> SocialLearner:
    me = forager_model(layout, RED, Traits(1 / 6, horizon, 25.0))
    expert = Traits(accuracy, expert_horizon, 25.0)
    assumptions = Assumptions(expert, preference, unexplained, foresee, actual_accuracy)
    return SocialLearner.new(me, assumptions, social_curiosity)


def make_watcher(
    layout: Layout,
    preference: str = "inferred",
    accuracy: float = 0.7,
    expert_horizon: int = 9,
    unexplained: float = 0.01,
    p_red: float = 0.5,
    actual_accuracy: float | None = None,
) -> grid.Watcher:
    wants = grid.FOODS if preference == "inferred" else ("red",)
    watcher = grid.Watcher(
        cells_of(layout),
        p_red=p_red,
        accuracy=accuracy,
        horizon=expert_horizon,
        epsilon=unexplained,
        wants=wants,
    )
    if actual_accuracy is not None:  # its cue is doubted; its forager stays the same
        share = {"red": p_red, "blue": 1 - p_red} if len(wants) > 1 else {wants[0]: 1.0}
        for x, m, w in watcher.weights:
            likelihood = grid.cue_likelihood(m, x, actual_accuracy)
            watcher.weights[x, m, w] = share[w] / 6 * likelihood
    return watcher


def joint_of(watcher: grid.Watcher) -> np.ndarray:
    return np.array([watcher.weights.get(h, 0.0) for h in HYPOTHESES])


def replay(
    layout: Layout,
    contents: int,
    walk: list[str],
    learner: SocialLearner,
    watcher: grid.Watcher,
    rng: np.random.Generator,
    steps: int | None = None,
) -> Iterator[tuple[SocialBelief, grid.Watcher, dict[str, Any]]]:
    """A learner that moves at random (never eating red) beside the walk, both beliefs updated.

    Yields after the start and after every step.
    """
    cells = cells_of(layout)
    env = ForagingEnv(layout, contents, wants=RED, cue=NO_CUE, steps=9)
    belief = learner.infer_states(env.reset(), learner.prior())
    cell = grid.START
    yield belief, watcher, {"cell": cell}
    for action in walk[:steps]:
        content = grid.holds(cells, grid.MAPS[contents], cell)
        options = [a for a in grid.allowed(cells, cell) if not (a == "eat" and content == "red")]
        own = str(rng.choice(options))
        observation = env.step(grid.ACTIONS.index(own), grid.ACTIONS.index(action))
        belief = learner.infer_states(observation, belief)
        cell = grid.move(cell, own)
        watcher.see_expert(action)
        watcher.see_own(cell, grid.holds(cells, grid.MAPS[contents], cell))
        yield belief, watcher, {"cell": cell}
        if env.done:
            return
