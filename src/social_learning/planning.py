"""Sophisticated inference over the rest of the episode, by backward induction.

The value of an action is minus its expected free energy, in nats:

    Q(b, a) = E[C] + I(hidden ; o | a) + E_o[ sum_a' P(a' | b') Q(b', a') ]
    P(a | b) ∝ exp(gamma Q(b, a))

with b the belief, o what the agent will observe and b' the belief after o. So the agent expects to
choose later as it chooses now: with a softmax over the actions that are possible in the cell. ``_backward`` computes it
from the last step to the first. Three facts make this exact and small:

- An agent sees a patch without error, so what it can learn by itself is one of 16 states of
  knowledge (``POSSIBLE``).
- The expert ignores the learner, so what it will have shown after j steps does not depend on where
  the learner walks. Hypotheses that predict the same expert moves so far form one *group*.
- So a future belief is fixed by [group, known, cell]. An agent that watches nobody has one group.

The rules of the world come from the ``Model``:
where actions lead and what feeds (B), what a patch shows (A), and what steps and food are worth (C).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from social_learning.env import (
    ACTIONS,
    BLUE,
    CELLS,
    EAT,
    MAPS,
    NO_CUE,
    NO_PATCH,
    RED,
    Layout,
    allowed,
)
from social_learning.maths import softmax, x_log_x
from social_learning.model import (
    CELL,
    CUE,
    EATING,
    FED,
    FIRST,
    HUNGRY,
    MAP,
    MEAL,
    PATCH,
    Floats,
    Model,
    Traits,
    forager_model,
)

Integers = NDArray[np.int64]

# ---- What an agent can know about the map ----


def _states_of_knowledge() -> NDArray[np.bool_]:
    """possible[known, map]: nothing known, one patch known (9), or the whole map (6)."""
    states = [np.ones(len(MAPS), dtype=bool)]
    for state in states:
        for patch in range(MAPS.shape[1]):
            for content in range(NO_PATCH):
                left = state & (MAPS[:, patch] == content)
                if left.any() and not any((left == other).all() for other in states):
                    states.append(left)
    return np.array(states)


POSSIBLE = _states_of_knowledge()
NOTHING_KNOWN = 0


def knowledge(maps: NDArray[np.bool_]) -> int:
    """The most specific state of knowledge that leaves open every map still held possible."""
    covers = ~(maps & ~POSSIBLE).any(axis=1)
    return int(np.argmin(np.where(covers, POSSIBLE.sum(axis=1), len(MAPS) + 1)))


def _known_after() -> Integers:
    """known[map, visited]: the state of knowledge after visiting a set of patches (a bit mask)."""
    table = np.zeros((len(MAPS), 8), dtype=np.int64)
    for contents, visited in np.ndindex(table.shape):
        seen = [patch for patch in range(3) if visited >> patch & 1]
        table[contents, visited] = knowledge((MAPS[:, seen] == MAPS[contents, seen]).all(axis=1))
    return table


KNOWN_AFTER = _known_after()


# ---- The rules of the world, read off the model ----


def next_cell(model: Model) -> Integers:
    """next_cell[cell, action], from B."""
    return np.asarray(model.B[CELL].argmax(axis=0))


@dataclass(frozen=True)
class _Rules:
    """What the recursion reads off a model, for the states of knowledge that can still come."""

    states: Integers  # the states of knowledge, the present one first
    possible: Floats  # [map, known]
    seeing: Integers  # [known, patch, content]: the next state; len(states) if impossible
    feeds: NDArray[np.bool_]  # [known, patch]: eating there is sure to give the wanted food
    next_cell: Integers  # [cell, action]
    allowed: NDArray[np.bool_]  # [cell, action]
    step: float  # C of a step without food
    meal: float  # C of the step in which it eats


@lru_cache(maxsize=None)
def _rules(model: Model, known: int) -> _Rules:
    cells = list(model.layout)
    shows = model.A[PATCH][:NO_PATCH, :, cells] > 0  # [content, map, patch]
    fed = model.B[EATING][FED, HUNGRY, :, cells, EAT] > 0  # [patch, map]
    states = [POSSIBLE[known]]
    seeing: list[list[list[int]]] = []
    for state in states:  # grows while it is read
        row = []
        for patch in range(len(cells)):
            row.append([_number(states, state & shows[content, :, patch]) for content in range(3)])
        seeing.append(row)
    after = np.array(seeing)
    after[after < 0] = len(states)
    return _Rules(
        states=np.array([knowledge(state) for state in states]),
        possible=np.array(states).T.astype(float),
        seeing=after,
        feeds=np.array([(fed | ~state).all(axis=1) for state in states]),
        next_cell=next_cell(model),
        allowed=np.array([allowed(model.layout, cell) for cell in range(CELLS)]),
        step=float(model.C[MEAL][HUNGRY]),
        meal=float(model.C[MEAL][FED]),
    )


def _number(states: list[NDArray[np.bool_]], state: NDArray[np.bool_]) -> int:
    """The place of a state in the list, added if it is new; -1 for a state without any map."""
    if not state.any():
        return -1
    for number, other in enumerate(states):
        if (other == state).all():
            return number
    states.append(state)
    return len(states) - 1


# ---- The recursion ----


def _backward(
    model: Model, rules: _Rules, leaves: Floats, splits: Sequence[Integers], curious: bool
) -> Iterator[Floats]:
    """Yields Q[group, known, cell, action] for 1, 2, ... steps left.

    leaves[group, map] is the probability of each map and complete sequence of expert moves.
    splits[j] is the first child, after j+1 moves, of each group after j moves.
    weight[group, known] is the probability of a future belief. ``value`` and ``arrive`` are
    multiplied by it, so that an expectation over observations is a sum.
    arrive[group, known, cell] is the value of an action that leads to a cell.
    """
    patches = list(model.layout)
    mass = leaves
    weight, potential = _potential(mass, rules, curious)
    value = np.zeros((*weight.shape, CELLS))  # of the choice after; none after the last step
    for first_child in reversed(splits):
        # E_o over what the patch shows. Information is the potential before minus after.
        landed = value - potential[:, :, None]
        at_patch = np.zeros((len(mass), len(rules.states) + 1, len(patches)))
        at_patch[:, :-1] = landed[:, :, patches]
        for patch, cell in enumerate(patches):
            landed[:, :, cell] = at_patch[:, rules.seeing[:, patch], patch].sum(axis=-1)
        # E_o over what the expert does: add up the groups its next move tells apart.
        if len(first_child) == len(mass):
            arrive = landed
        else:
            mass = np.add.reduceat(mass, first_child, axis=0)
            weight, potential = _potential(mass, rules, curious)
            arrive = np.add.reduceat(landed, first_child, axis=0)
        arrive += (potential + rules.step * weight)[:, :, None]
        q = _action_values(rules, patches, arrive, weight)
        yield q
        # E_a' under the softmax. An impossible action has probability 0.
        chosen = softmax(q, model.traits.gamma) * np.where(rules.allowed, q, 0.0)
        value = weight[:, :, None] * chosen.sum(axis=-1)


def _action_values(rules: _Rules, patches: list[int], arrive: Floats, weight: Floats) -> Floats:
    """Q[group, known, cell, action]; minus infinity where an action is not possible. Beliefs that
    cannot come have value 0. Eating anything but the wanted food is staying."""
    after = weight[:, :, None]
    q = np.divide(arrive, after, np.zeros_like(arrive), where=after > 0)[:, :, rules.next_cell]
    for patch, cell in enumerate(patches):
        q[:, rules.feeds[:, patch], cell, EAT] = rules.meal
    q[:, :, ~rules.allowed] = -np.inf
    return q


def _potential(mass: Floats, rules: _Rules, curious: bool) -> tuple[Floats, Floats]:
    """``weight``, and the function of the belief whose expected drop is the information gained.

    Everything hidden is the map x and the expert z, and I(x, z ; o) = I(x ; o) + I(z ; o | x).
    Imagined observations are certain given x and z, so I(x, z ; o) is their entropy H(o). Without
    social curiosity the second term, H(o | x), is taken out.
    """
    weight = mass @ rules.possible
    total = x_log_x(weight)
    return weight, total if curious else total - x_log_x(mass) @ rules.possible


# ---- Plans ----


def plan(
    model: Model,
    cell: int,
    weights: Floats,
    maps: Integers,
    expert_moves: Integers,
    curious: bool,
) -> Floats:
    """Q of each of the six actions now; minus infinity where an action is not possible.

    weights[hypothesis], maps[hypothesis] and expert_moves[hypothesis, step] give each hypothesis's
    probability, its map and what it says the expert will do in every step that is left.
    """
    leaf, splits = _group(expert_moves)
    leaves = np.zeros((leaf.max() + 1, len(MAPS)))
    np.add.at(leaves, (leaf, maps), weights)
    rules = _rules(model, knowledge(leaves.any(axis=0)))
    for q in _backward(model, rules, leaves, splits, curious):
        pass
    return np.asarray(q[0, 0, cell])


def plan_alone(model: Model, cell: int, maps: Floats, ahead: int) -> Floats:
    """``plan`` for an agent that expects to see nothing of anybody else."""
    nobody = np.zeros((len(MAPS), ahead), dtype=np.int64)
    return plan(model, cell, maps, np.arange(len(MAPS)), nobody, curious=False)


@lru_cache(maxsize=None)
def action_values(layout: Layout, traits: Traits) -> Floats:
    """Q of a forager with these traits that watches nobody, in every state and for either food:
    [wants, cue, steps ahead - 1, known, cell, action].

    It starts from its belief after each cue (its row of A, normalised), or from D for ``NO_CUE``.
    States of knowledge that a cue rules out are never reached; their values are 0.
    """
    return np.stack([_values_everywhere(forager_model(layout, w, traits)) for w in (RED, BLUE)])


def _values_everywhere(model: Model) -> Floats:
    horizon = model.traits.horizon
    likelihood = model.A[CUE][:NO_CUE, :, FIRST]
    after_cue = likelihood / likelihood.sum(axis=1, keepdims=True)
    beliefs = np.vstack([after_cue, model.D[MAP]])
    rules = _rules(model, NOTHING_KNOWN)
    apart = [np.arange(len(beliefs))] * horizon  # one group per starting belief, never told apart
    values = np.empty((len(beliefs), horizon, len(POSSIBLE), CELLS, ACTIONS))
    for before, q in enumerate(_backward(model, rules, beliefs, apart, curious=False)):
        values[:, before, rules.states] = q
    return values


# ---- Groups of hypotheses ----


def _group(expert_moves: Integers) -> tuple[Integers, tuple[Integers, ...]]:
    """Sort hypotheses by the expert moves they predict, expert_moves[hypothesis, step].

    Returns each hypothesis's leaf (its complete sequence) and, for each step, the first child of
    every group. One sort puts every group in one run of leaves.
    """
    steps = expert_moves.shape[1]
    code = expert_moves @ ACTIONS ** np.arange(steps, dtype=np.int64)[::-1]
    return _group_codes(code.tobytes(), steps)


@lru_cache(maxsize=32_768)
def _group_codes(code: bytes, steps: int) -> tuple[Integers, tuple[Integers, ...]]:
    """``_group`` of each hypothesis's sequence written as one number. The same ones come up again
    and again, so the answers are shared and read-only."""
    sequence, leaf = np.unique(np.frombuffer(code, dtype=np.int64), return_inverse=True)
    starts = []
    for step in range(steps + 1):
        prefix = sequence // ACTIONS ** (steps - step)
        starts.append(np.flatnonzero(np.append(True, prefix[1:] != prefix[:-1])))
    splits = tuple(np.flatnonzero(np.isin(starts[j + 1], starts[j])) for j in range(steps))
    for shared in (leaf, *splits):
        shared.flags.writeable = False
    return leaf, splits
