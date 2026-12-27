"""The learner that knows an expert's rule, against brute force over every possibility."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product

import numpy as np
import pytest

from social_learning.analysis.rules import knows_rule
from social_learning.env import (
    ACTIONS,
    CELLS,
    EAT,
    MOVE_TO,
    START,
    Layout,
    World,
    allowed,
)
from social_learning.episodes import habit_move, scripted, smells_food
from social_learning.maths import ImpossibleEvidence
from tests.episodes import some_layouts

RULES = {"scripted": scripted, "smells_food": smells_food}
LAYOUTS = some_layouts(4, seed=3)
P_RED = 0.8
ACCURACY = 0.7


def worlds(kind: str) -> Iterator[tuple[float, int, int, int | None]]:
    """(prior, wants, map, expert_cue) of every world the rule's learner holds possible."""
    for wants, contents in product(range(2), range(6)):
        prior = (P_RED if wants == 0 else 1 - P_RED) / 6
        if kind == "smells_food":
            yield prior, wants, contents, None
            continue
        for expert_cue in range(6):
            share = ACCURACY if expert_cue == contents else (1 - ACCURACY) / 5
            yield prior * share, wants, contents, expert_cue


def walk_in(
    kind: str, layout: Layout, wants: int, contents: int, expert_cue: int | None
) -> list[int]:
    return RULES[kind](World(layout, contents, expert_cue, wants, learner_cue=0), 9)


def explain(kind: str, layout: Layout, actions: list[int]) -> tuple:
    return knows_rule(kind, layout, ACCURACY, np.log([P_RED, 1 - P_RED]), actions)


@pytest.mark.parametrize("kind", RULES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_matches_enumeration(kind: str, layout: Layout) -> None:
    held = [(p, w, x, walk_in(kind, layout, w, x, m)) for p, w, x, m in worlds(kind)]
    for _, _, _, seen in held[::7]:
        scores, maps = explain(kind, layout, seen)
        before = 1.0
        for t in range(9):
            left = [(p, w, x) for p, w, x, walk in held if walk[: t + 1] == seen[: t + 1]]
            total = sum(p for p, _, _ in left)
            assert scores[t] == pytest.approx(np.log(total / before), abs=1e-12)
            expected = [sum(p for p, _, x in left if x == c) / total for c in range(6)]
            assert maps[t] == pytest.approx(expected, abs=1e-12)
            before = total


@pytest.mark.parametrize("kind", RULES)
@pytest.mark.parametrize("steps", [3, 9])
def test_watching_cannot_lose_information_on_average(kind: str, steps: int) -> None:
    """The mutual information of the map and the walk, over exactly the learner's prior."""
    for layout in LAYOUTS:
        expected = 0.0
        for prior, wants, contents, expert_cue in worlds(kind):
            seen = walk_in(kind, layout, wants, contents, expert_cue)[:steps]
            expected += prior * np.log2(6 * explain(kind, layout, seen)[1][-1][contents])
        assert expected >= -1e-12


def test_a_walk_no_world_gives_raises() -> None:
    with pytest.raises(ImpossibleEvidence):
        explain("smells_food", LAYOUTS[0], [2, 2, 2])


def wanderings(steps: int) -> dict[tuple[int, ...], float]:
    """Every walk of an expert that ignores food with its probability, target by target."""
    walks: dict[tuple[int, ...], float] = {}

    def go(cell: int, target: int, actions: tuple[int, ...], probability: float) -> None:
        if len(actions) == steps:
            walks[actions] = walks.get(actions, 0.0) + probability
            return
        targets = [t for t in range(CELLS) if t != cell] if cell == target else [target]
        for chosen in targets:
            action = habit_move(cell, chosen)
            after = int(MOVE_TO[cell, action])
            go(after, chosen, (*actions, action), probability / len(targets))

    go(START, START, (), 1.0)
    return walks


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_wandering_probabilities_match_enumeration(steps: int) -> None:
    """Every sequence of actions: the possible ones have their enumerated probabilities, which sum
    to 1, and the others are impossible. Nothing is learned about the map."""
    walks = wanderings(steps)
    log_wants = np.log([P_RED, 1 - P_RED])
    total = 0.0
    for actions in product(range(ACTIONS), repeat=steps):
        arguments = ("ignores_food", LAYOUTS[0], ACCURACY, log_wants, actions)
        if actions not in walks:
            with pytest.raises(ImpossibleEvidence):
                knows_rule(*arguments)
            continue
        scores, maps = knows_rule(*arguments)
        assert np.exp(sum(scores)) == pytest.approx(walks[actions])
        assert np.array(maps) == pytest.approx(1 / 6)
        total += np.exp(sum(scores))
    assert total == pytest.approx(1)


def test_wandering_over_a_whole_episode() -> None:
    """Longer walks pass several targets: every walk of 6 steps."""
    walks = wanderings(6)
    assert sum(walks.values()) == pytest.approx(1)
    for actions, probability in list(walks.items())[::50]:
        scores = knows_rule("ignores_food", LAYOUTS[0], ACCURACY, np.zeros(2), actions)[0]
        assert np.exp(sum(scores)) == pytest.approx(probability)


@pytest.mark.parametrize("kind", ["smells_food", "ignores_food"])
def test_an_unexplained_share_makes_every_possible_walk_possible(kind: str) -> None:
    """The probabilities of all possible walks sum to 1, also those the rule never takes, and what
    is learned about the map averages back to the uniform belief."""
    layout, total, belief = LAYOUTS[0], 0.0, np.zeros(6)
    walks: list[tuple[tuple[int, ...], int]] = [((), START)]
    for _ in range(4):
        walks = [
            ((*walk, action), cell if action == EAT else int(MOVE_TO[cell, action]))
            for walk, cell in walks
            for action in np.flatnonzero(allowed(layout, cell)).tolist()
        ]
    for actions, _ in walks:
        scores, maps = knows_rule(kind, layout, 1.0, np.log([P_RED, 1 - P_RED]), actions, 0.05)
        total += np.exp(sum(scores))
        belief += np.exp(sum(scores)) * maps[-1]
    assert total == pytest.approx(1)
    assert belief == pytest.approx(1 / 6)


def test_the_first_unexplained_move_costs_its_share() -> None:
    """Staying at the start is no move of the rule: it gets the share over the possible actions."""
    layout, stay = LAYOUTS[0], 2
    scores, maps = knows_rule("smells_food", layout, 1.0, np.log([0.5, 0.5]), [stay], 0.05)
    assert scores[0] == pytest.approx(np.log(0.05 / allowed(layout, START).sum()))
    assert maps[0] == pytest.approx(1 / 6)


def test_a_script_cannot_leave_moves_unexplained() -> None:
    with pytest.raises(ValueError, match="without an unexplained share"):
        knows_rule("scripted", LAYOUTS[0], ACCURACY, np.zeros(2), [0], 0.01)
