"""A learner that knows the rule of an expert that follows one: the reference beside such experts.

It stays at the start, checks nothing and sees the expert's whole walk. It infers exactly what the
rule lets it: ``scripted`` and ``smells_food`` walks are fixed by what the expert wants, the map and
(if scripted) its cue. An expert that ``ignores_food`` shows nothing about any of these, and only
its hidden target is followed to say how likely its moves are.

As one of several explanations a learner weighs, a rule may leave a share of the moves unexplained,
as the learners of ``social.py`` do. The rule then goes on from wherever the expert went.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from itertools import product

import numpy as np
from numpy.typing import NDArray

from social_learning.env import (
    CELLS,
    DISTANCE,
    EAT,
    MAPS,
    START,
    STAY,
    Layout,
    World,
    allowed,
    destination,
)
from social_learning.episodes import SMELL_REACH, habit_move, scripted
from social_learning.maths import condition, log
from social_learning.model import Floats, cue_likelihood

Explained = tuple[list[float], list[Floats]]
"""After each action: its log probability given the earlier ones, and the belief about the map."""


def knows_rule(
    kind: str,
    layout: Layout,
    accuracy: float,
    log_wants: Floats,
    actions: Sequence[int],
    unexplained: float = 0.0,
) -> Explained:
    """Explain one walk, starting from a uniform belief about the map and ``log_wants``.

    ``accuracy`` is that of the cue of a scripted expert. ``unexplained`` is the share spread
    over every possible action; a script says nothing once it is left, so there it must be 0.
    """
    shares = _unexplained_shares(layout, actions, unexplained)
    if kind == "ignores_food":
        maps = [np.full(len(MAPS), 1 / len(MAPS)) for _ in actions]
        return _wandering(actions, unexplained, shares), maps
    if kind == "scripted":
        if unexplained:
            raise ValueError("a scripted expert is only explained without an unexplained share")
        cues: Sequence[int | None] = range(len(MAPS))
    elif kind == "smells_food":
        cues = (None,)
    else:
        raise ValueError(f"no rule is known for an expert of kind {kind!r}")
    hypotheses = list(product(range(2), range(len(MAPS)), cues))
    wants = np.array([w for w, _, _ in hypotheses])
    contents = np.array([x for _, x, _ in hypotheses])
    log_q = log_wants[wants] - np.log(len(MAPS))
    if kind == "scripted":
        cue = np.array([m for _, _, m in hypotheses])
        log_q = log_q + log(cue_likelihood(accuracy)[cue, contents])
    seen = tuple(actions)
    if kind == "scripted":
        moves = np.array([_script(layout, *h, len(seen)) for h in hypotheses])
    else:
        foods = [layout[list(MAPS[x]).index(w)] for w, x, _ in hypotheses]
        moves = np.array([_smelling(layout, food, seen) for food in foods])
    scores, maps = [], []
    for step, action in enumerate(actions):
        likelihood = (1.0 - unexplained) * (moves[:, step] == action) + shares[step]
        log_q, score = condition(log_q, log(likelihood))
        scores.append(score)
        maps.append(np.bincount(contents, np.exp(log_q), len(MAPS)))
    return scores, maps


@lru_cache(maxsize=None)
def _script(
    layout: Layout,
    wants: int,
    contents: int,
    expert_cue: int,
    steps: int,
) -> tuple[int, ...]:
    """What the expert would do in a world that might be the true one."""
    world = World(
        layout, contents, expert_cue, wants, learner_cue=contents
    )  # the learner's cue plays no part
    return tuple(scripted(world, steps))


def _unexplained_shares(layout: Layout, actions: Sequence[int], unexplained: float) -> list[float]:
    """The part of each action's probability that no explanation covers."""
    cell, shares = START, []
    for action in actions:
        possible = allowed(layout, cell)
        shares.append(unexplained * float(possible[action]) / float(possible.sum()))
        cell = destination(cell, action)
    return shares


def _smelling(layout: Layout, food: int, actions: Sequence[int]) -> list[int]:
    """What an expert that smells its food would do at each step, given its actions before it."""
    cell, left, fed, moves = START, list(layout), False, []
    for action in actions:
        if fed:
            moves.append(STAY)
        elif cell == food:
            moves.append(EAT)
        elif DISTANCE[cell, food] <= SMELL_REACH:
            moves.append(habit_move(cell, food))
        else:
            left = [patch for patch in left if DISTANCE[cell, patch] > SMELL_REACH]
            nearest = min(left, key=lambda patch: int(DISTANCE[cell, patch]))
            moves.append(habit_move(cell, nearest))
        fed = fed or (action == EAT and cell == food)
        cell = destination(cell, action)
    return moves


@lru_cache(maxsize=None)
def _habit_moves(cell: int) -> NDArray[np.int64]:
    """The habit's move from a cell to each target; -1 for the cell itself."""
    return np.array([-1 if t == cell else habit_move(cell, t) for t in range(CELLS)])


def _wandering(actions: Sequence[int], unexplained: float, shares: Sequence[float]) -> list[float]:
    """Exact filtering over the hidden target of an expert that ignores food.

    Whenever it arrives, and at the start, the next target is any other open cell.
    """
    cell, scores = START, []
    log_target = log(np.eye(CELLS)[START])
    for action, share in zip(actions, shares):
        target = np.exp(log_target)
        arrived = target[cell]
        target[cell] = 0.0
        others = [other for other in range(CELLS) if other != cell]
        target[others] += arrived / len(others)
        likelihood = (1.0 - unexplained) * (_habit_moves(cell) == action) + share
        log_target, score = condition(log(target), log(likelihood))
        scores.append(score)
        cell = destination(cell, action)
    return scores
