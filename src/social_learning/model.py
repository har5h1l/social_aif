"""The generative model of the foraging task: A, B, C and D, in pymdp's layout.

Expert and learner have the same model. They differ only in what they want and in their ``Traits``.
pymdp updates beliefs with these arrays (``agent.py``), the planner reads its rules off them
(``planning.py``), and the learner's model of the expert is built from them (``expert_model.py``).

| Hidden factor | States |
| --- | --- |
| ``MAP`` | the 6 ways to fill the patches |
| ``CELL`` | the 21 cells |
| ``EATING`` | hungry, fed (has just eaten what it wants), finished |
| ``PHASE`` | first step or later, so that the cue is seen once |

| Outcome | Shows | Depends on |
| --- | --- | --- |
| ``CUE`` | the map the cue shows | map, phase |
| ``PATCH`` | what the cell holds | map, cell |
| ``PLACE`` | the cell | cell |
| ``MEAL`` | the eating state, the only outcome with a value in C | eating |
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from social_learning.env import (
    ACTIONS,
    CELLS,
    EAT,
    MAPS,
    NO_CUE,
    NO_PATCH,
    START,
    Layout,
    destination,
)

Floats = NDArray[np.float64]

MAP, CELL, EATING, PHASE = range(4)
CUE, PATCH, PLACE, MEAL = range(4)
HUNGRY, FED, FINISHED = range(3)
FIRST, LATER = range(2)


@dataclass(frozen=True)
class Traits:
    """What can differ between foragers of the same kind, apart from what they want."""

    accuracy: float  # how often its cue shows the true map
    horizon: int  # how many steps it looks ahead
    gamma: float  # choice precision
    food: float = 4.0  # in nats, as is the step cost
    step: float = -0.08

    def ahead(self, steps_left: int) -> int:
        """How far ahead it plans: to its horizon or the end of the episode."""
        return min(self.horizon, steps_left)


@dataclass(frozen=True, eq=False)
class Model:
    """The arrays of one forager on one layout. Built once by ``forager_model`` and never changed."""

    layout: Layout
    wants: int
    traits: Traits
    A: list[Floats]
    B: list[Floats]
    C: list[Floats]
    D: list[Floats]
    A_dependencies: tuple[tuple[int, ...], ...] = ((MAP, PHASE), (MAP, CELL), (CELL,), (EATING,))
    B_dependencies: tuple[tuple[int, ...], ...] = ((MAP,), (CELL,), (EATING, MAP, CELL), (PHASE,))

    def on(self, layout: Layout) -> Model:
        """The same forager on another layout."""
        return forager_model(layout, self.wants, self.traits)


@lru_cache(maxsize=None)
def forager_model(layout: Layout, wants: int, traits: Traits) -> Model:
    return Model(
        layout=layout,
        wants=wants,
        traits=traits,
        A=[_A_cue(traits.accuracy), _A_patch(layout), np.eye(CELLS), np.eye(3)],
        B=[_B_map(), B_cell(), B_eating(layout, wants), _B_phase()],
        C=[
            np.zeros(NO_CUE + 1),
            np.zeros(NO_PATCH + 1),
            np.zeros(CELLS),
            np.array([traits.step, traits.food + traits.step, 0.0]),
        ],
        D=[
            np.full(len(MAPS), 1 / len(MAPS)),
            np.eye(CELLS)[START],
            np.eye(3)[HUNGRY],
            np.eye(2)[0],
        ],
    )


# ---- A: what each hidden state shows ----


def cue_likelihood(accuracy: float) -> Floats:
    """P(cued map | map): right with probability ``accuracy``, else any other map."""
    maps = len(MAPS)
    return np.where(np.eye(maps, dtype=bool), accuracy, (1.0 - accuracy) / (maps - 1))


def _A_cue(accuracy: float) -> Floats:
    """P(cue | map, phase)."""
    A = np.zeros((NO_CUE + 1, len(MAPS), 2))
    A[:NO_CUE, :, FIRST] = cue_likelihood(accuracy)
    A[NO_CUE, :, LATER] = 1.0
    return A


def _A_patch(layout: Layout) -> Floats:
    """P(what the cell holds | map, cell)."""
    A = np.zeros((NO_PATCH + 1, len(MAPS), CELLS))
    A[NO_PATCH] = 1.0
    for patch, cell in enumerate(layout):
        A[NO_PATCH, :, cell] = 0.0
        A[MAPS[:, patch], np.arange(len(MAPS)), cell] = 1.0
    return A


# ---- B: what each action does ----


def _B_map() -> Floats:
    """P(next map | map, action): it never changes."""
    return np.repeat(np.eye(len(MAPS))[:, :, None], ACTIONS, axis=2)


def B_cell() -> Floats:
    """P(next cell | cell, action). Eating and blocked moves leave the agent where it is."""
    B = np.zeros((CELLS, CELLS, ACTIONS))
    for cell in range(CELLS):
        for action in range(ACTIONS):
            B[destination(cell, action), cell, action] = 1.0
    return B


def B_eating(layout: Layout, wants: int) -> Floats:
    """P(next eating state | eating state, map, cell, action). Only the wanted food changes it."""
    B = np.zeros((3, 3, len(MAPS), CELLS, ACTIONS))
    B[HUNGRY, HUNGRY] = 1.0
    B[FINISHED, FED] = B[FINISHED, FINISHED] = 1.0
    for patch, cell in enumerate(layout):
        holds_food = MAPS[:, patch] == wants
        B[HUNGRY, HUNGRY, holds_food, cell, EAT] = 0.0
        B[FED, HUNGRY, holds_food, cell, EAT] = 1.0
    return B


def _B_phase() -> Floats:
    """P(next phase | phase, action): every step after the first is later."""
    B = np.zeros((2, 2, ACTIONS))
    B[LATER] = 1.0
    return B
