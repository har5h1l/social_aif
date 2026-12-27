"""The learner's model of the expert: a forager like itself.

A hypothesis h = (what the expert wants, the map, the expert's cue) is one of 72. Two functions
play the part of A and B for the expert:

- ``A_expert[action, h]``: the expert's own policy is the likelihood of what it does;
- ``B_expert``: where an action leaves the expert, under each hypothesis.

Both are built from the forager's model, with the ``Traits`` that the learner assumes.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from social_learning.env import ACTIONS, BLUE, CELLS, MAPS, RED, START, STAY, Layout, allowed
from social_learning.maths import best_action, entropy, softmax, x_log_x
from social_learning.model import (
    FED,
    HUNGRY,
    B_cell,
    B_eating,
    Floats,
    Traits,
    cue_likelihood,
)
from social_learning.planning import KNOWN_AFTER, action_values

WANTS, CONTENTS, EXPERT_CUE = (axis.ravel() for axis in np.indices((2, len(MAPS), len(MAPS))))
"""The 72 hypotheses: what the expert wants, the map, and the map its cue shows."""

PerHypothesis = int | NDArray[np.int64]


@dataclass(frozen=True)
class ExpertState:
    """Where the expert is. A learner sees the cell and the patches visited, so they are single
    numbers; when it imagines the expert's moves they differ between hypotheses."""

    cell: PerHypothesis
    visited: PerHypothesis  # patches the expert has been to, as a bit mask
    fed: NDArray[np.bool_]  # [h]: has it eaten what it wants?


EXPERT_START = ExpertState(START, 0, np.zeros(len(WANTS), dtype=bool))


@dataclass(frozen=True)
class Assumptions:
    """What the learner takes for granted about the expert.

    ``expert.accuracy`` is how accurate the expert takes its cue to be. ``actual_accuracy`` is how
    often the learner takes that cue to be actually right; without one, the two are the same.
    """

    expert: Traits  # of the forager it takes the expert to be
    preference: str  # "inferred", "equal" (the expert wants what I want) or "given" (told)
    unexplained: float  # chance of an action the explanation does not cover
    foresee_expert: bool  # plan with what the expert will still show
    actual_accuracy: float | None  # None: expert.accuracy

    @property
    def A_expert_cue(self) -> Floats:
        """P(the expert's cue | the map), as [expert cue, map]."""
        actual = self.actual_accuracy
        return cue_likelihood(self.expert.accuracy if actual is None else actual)


def A_expert(
    layout: Layout, expert: Traits, unexplained: float, state: ExpertState, steps_left: int
) -> Floats:
    """P(expert's next action | h), as [action, h].

    The softmax policy of the expert's forager, or staying once it has eaten. The expert does
    something else with probability ``unexplained``: then every possible action is equally likely.
    """
    possible = allowed(layout, int(state.cell))
    explained = _policy(layout, expert, state, steps_left)
    explained[state.fed] = np.eye(ACTIONS)[STAY]
    return ((1.0 - unexplained) * explained + unexplained * possible / possible.sum()).T


def B_expert(layout: Layout, state: ExpertState, action: PerHypothesis) -> ExpertState:
    """The state after an action (one for all hypotheses, or one for each)."""
    leads_to, patch_bit, feeds = _transitions(layout)
    return ExpertState(
        cell=leads_to[state.cell, action],
        visited=state.visited | patch_bit[leads_to[state.cell, action]],
        fed=state.fed | feeds[WANTS, CONTENTS, state.cell, action],
    )


def imagined_moves(
    layout: Layout, expert: Traits, state: ExpertState, steps_left: int
) -> NDArray[np.int64]:
    """The expert's moves to the end of the episode under each hypothesis, [h, step].

    It is imagined taking its best action each time (inference uses its softmax).
    """
    return _imagined_moves(
        layout, expert, int(state.cell), int(state.visited), state.fed.tobytes(), steps_left
    )


@lru_cache(maxsize=None)
def _imagined_moves(
    layout: Layout, expert: Traits, cell: int, visited: int, fed: bytes, steps_left: int
) -> NDArray[np.int64]:
    """Every learner and episode that reaches the same state shares the answer, so it is read-only."""
    everyone = np.ones(len(WANTS), dtype=np.int64)
    state = ExpertState(cell * everyone, visited * everyone, np.frombuffer(fed, dtype=bool))
    moves = np.empty((len(WANTS), steps_left), dtype=np.int64)
    for step in range(steps_left):
        best = best_action(_policy(layout, expert, state, steps_left - step))
        moves[:, step] = np.where(state.fed, STAY, best)
        state = B_expert(layout, state, moves[:, step])
    moves.flags.writeable = False
    return moves


def _policy(layout: Layout, expert: Traits, state: ExpertState, steps_left: int) -> Floats:
    """The softmax policy of a hungry expert, [h, action]. It knows its cue and what it has seen."""
    ahead = expert.ahead(steps_left)
    known = KNOWN_AFTER[CONTENTS, state.visited]
    values = action_values(layout, expert)[WANTS, EXPERT_CUE, ahead - 1, known, state.cell]
    return softmax(values, expert.gamma)


@lru_cache(maxsize=None)
def _transitions(
    layout: Layout,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]:
    """Read off B: the next cell [cell, action], and whether it feeds [wants, map, cell, action].
    Also the bit of the patch in each cell. None of these depend on the traits."""
    patch_bit = np.zeros(CELLS, dtype=np.int64)
    patch_bit[list(layout)] = 1 << np.arange(len(layout))
    feeds = np.stack([B_eating(layout, wants)[FED, HUNGRY] > 0 for wants in (RED, BLUE)])
    return np.asarray(B_cell().argmax(axis=0)), patch_bit, feeds


# ---- What a glimpse tells ----


@lru_cache(maxsize=None)
def glimpse_likelihood(
    layout: Layout, contents: int, expert: Traits, unexplained: float, look: int, steps: int
) -> Floats:
    """P(what a glimpse shows | what the expert wants, its cue), as [sequence, wants, expert cue].

    A glimpse is the expert's first ``look`` actions, of ``steps``, on a known map. Every sequence
    of possible actions is listed, with the expert's softmax and the unexplained share.
    """
    sequences = [(np.ones(len(CONTENTS)), EXPERT_START)]
    for step in range(look):
        longer = []
        for probability, state in sequences:
            likelihood = A_expert(layout, expert, unexplained, state, steps - step)
            for action in np.flatnonzero(allowed(layout, int(state.cell))):
                after = B_expert(layout, state, int(action))
                longer.append((probability * likelihood[action], after))
        sequences = longer
    here = contents == CONTENTS
    return np.array([probability[here].reshape(2, -1) for probability, _ in sequences])


def _glimpse_prior(
    assumed: Assumptions, q_wants: Floats, layout: Layout, contents: int, look: int, steps: int
) -> tuple[Floats, Floats]:
    """``glimpse_likelihood`` under the assumptions, and q(wants, expert cue) on this map."""
    likelihood = glimpse_likelihood(
        layout, contents, assumed.expert, assumed.unexplained, look, steps
    )
    cue = assumed.A_expert_cue[:, contents]
    return likelihood, q_wants[:, None] * cue


def glimpse_information(
    assumed: Assumptions, q_wants: Floats, layout: Layout, contents: int, look: int, steps: int
) -> float:
    """I(w, m ; o | x): what a glimpse of this map is expected to tell about what the expert wants
    and which cue it got, in nats. ``q_wants`` is what the learner believes the expert wants."""
    likelihood, prior = _glimpse_prior(assumed, q_wants, layout, contents, look, steps)
    outcome = np.tensordot(likelihood, prior, axes=2)
    given_expert = -x_log_x(likelihood).sum(axis=0)
    return float(entropy(outcome) - (prior * given_expert).sum())


def glimpse_information_parts(
    assumed: Assumptions, q_wants: Floats, layout: Layout, contents: int, look: int, steps: int
) -> tuple[float, float]:
    """``glimpse_information`` in two parts: I(w ; o | x), about what the expert wants, and
    I(m ; o | x, w), about its cue."""
    likelihood, prior = _glimpse_prior(assumed, q_wants, layout, contents, look, steps)
    by_want = (likelihood * prior).sum(axis=2)  # P(o, w)
    given_want = entropy(by_want) - entropy(prior.sum(axis=1))  # H(o | w)
    given_expert = -x_log_x(likelihood).sum(axis=0)
    wants = entropy(by_want.sum(axis=1)) - given_want
    return float(wants), float(given_want - (prior * given_expert).sum())
