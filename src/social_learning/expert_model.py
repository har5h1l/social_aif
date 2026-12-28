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


# ---- Where the expert may be, when the learner does not see every move ----
# With a limited view (``env.View``) the learner's belief is a joint over the hypothesis and the
# expert's state: states[h, cell, visited, fed], in probabilities. An unseen move spreads it with
# the expert's softmax policy and the unexplained share, as ``A_expert`` and ``B_expert`` do.

STATE_SHAPE = (CELLS, 8, 2)
"""The expert's states: its cell, the patches it has visited (a bit mask), and whether it is fed."""


def expert_start() -> Floats:
    """[h, cell, visited, fed]: 1 where the expert starts, for every hypothesis."""
    states = np.zeros((len(WANTS), *STATE_SHAPE))
    states[:, START, 0, 0] = 1.0
    return states


def move_expert(
    layout: Layout, expert: Traits, unexplained: float, states: Floats, steps_left: int
) -> Floats:
    """P(action, h, next cell, next visited, next fed) from states[h, cell, visited, fed].

    Multiplies each state's probability by the probability of each action there, and puts it where
    the action leads. Summed over everything but h, it gives back the mass of each hypothesis.
    """
    leads_to, patch_bit, feeds = _transitions(layout)
    everyone = np.arange(len(WANTS))
    moved = np.zeros((ACTIONS, *states.shape))
    for cell, visited in zip(*np.nonzero(states.any(axis=(0, 3)))):
        possible = allowed(layout, int(cell))
        share = unexplained * possible / possible.sum()
        hungry = ExpertState(cell, visited, np.zeros(len(WANTS), dtype=bool))
        policies = (_policy(layout, expert, hungry, steps_left), np.eye(ACTIONS)[STAY])
        for fed, explained in enumerate(policies):
            mass = states[:, cell, visited, fed]
            if not mass.any():
                continue
            policy = (1.0 - unexplained) * np.broadcast_to(explained, (len(WANTS), ACTIONS)) + share
            for action in np.flatnonzero(possible):
                after = leads_to[cell, action]
                now_fed = (fed | feeds[WANTS, CONTENTS, cell, action]).astype(np.int64)
                np.add.at(
                    moved,
                    (action, everyone, after, visited | patch_bit[after], now_fed),
                    mass * policy[:, action],
                )
    return moved


def A_expert_states(
    layout: Layout, expert: Traits, unexplained: float, states: Floats, steps_left: int
) -> Floats:
    """P(expert's next action | h) when its state is uncertain, as [action, h]: ``A_expert``
    averaged over states[h, ...]."""
    by_action = move_expert(layout, expert, unexplained, states, steps_left).sum(axis=(2, 3, 4))
    mass = states.sum(axis=(1, 2, 3))
    return np.divide(by_action, mass, np.zeros_like(by_action), where=mass > 0)


def imagined_paths(
    layout: Layout, expert: Traits, states: NDArray[np.bool_], steps_left: int
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """The expert's best moves from every state still possible, and the cells they lead to.

    Returns the hypothesis, the moves [state, step] and the cells [state, step] of each possible
    state (states[h, cell, visited, fed]), in the order of ``np.nonzero``. A fed expert stays.
    """
    leads_to, _, _ = _transitions(layout)
    hypothesis, cell, visited, fed = np.nonzero(states)
    moves = np.full((len(hypothesis), steps_left), STAY, dtype=np.int64)
    hungry = ~fed.astype(bool)
    nobody_fed = np.zeros(len(WANTS), dtype=bool).tobytes()
    for start, seen in {(int(c), int(v)) for c, v in zip(cell[hungry], visited[hungry])}:
        here = hungry & (cell == start) & (visited == seen)
        paths = _imagined_moves(layout, expert, start, seen, nobody_fed, steps_left)
        moves[here] = paths[hypothesis[here]]
    cells = np.empty_like(moves)
    where = cell
    for step in range(steps_left):
        where = leads_to[where, moves[:, step]]
        cells[:, step] = where
    return hypothesis, moves, cells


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
