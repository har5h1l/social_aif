"""The rules of the experts that do not plan, in every world."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from social_learning import episodes
from social_learning.configs import stream_rng
from social_learning.env import (
    CELLS,
    DISTANCE,
    EAT,
    MAPS,
    RED,
    START,
    STAY,
    ForagingEnv,
    World,
    layouts,
)
from tests.references import grid

STEPS = 9
WORLDS = [
    World(layout, contents, expert_cue, wants, 0)
    for layout, contents, expert_cue, wants in product(layouts(), range(6), range(6), range(2))
]
WITHOUT_CUE = [replace(world, expert_cue=None) for world in WORLDS if world.expert_cue == 0]


def lived(world: World, actions: list[int]) -> list[tuple[int, int]]:
    """The expert's (cell, action) until it has eaten its food or the time is up.

    Checks on the way that the walk has the right length, is possible, and is padded with STAY.
    """
    assert len(actions) == STEPS
    env = ForagingEnv(world.layout, world.contents, wants=world.expert_wants, cue=0, steps=STEPS)
    env.reset()
    done = []
    for action in actions:
        if env.done:
            assert action == STAY
            continue
        done.append((env.cell, action))
        env.step(action)  # raises on an impossible action
    return done


def holds(world: World, contents: int, cell: int) -> int:
    return int(MAPS[contents, world.layout.index(cell)])


def assert_closer(cell: int, action: int, target: int) -> None:
    assert action != EAT
    after = grid.CELLS.index(grid.move(grid.CELLS[cell], grid.ACTIONS[action]))
    assert DISTANCE[after, target] == DISTANCE[cell, target] - 1


def test_the_habit_is_the_first_of_up_left_right_down_that_gets_closer() -> None:
    for cell, target in product(range(CELLS), repeat=2):
        if cell == target:
            continue
        here, there = grid.CELLS[cell], grid.CELLS[target]
        first = next(
            name
            for name in ("up", "left", "right", "down")
            if grid.shifted(here, name) in grid.CELLS
            and grid.distances(grid.shifted(here, name))[there] < grid.distances(here)[there]
        )
        assert grid.ACTIONS[episodes.habit_move(cell, target)] == first


def test_a_scripted_expert_follows_its_cue_until_it_has_seen_against_it() -> None:
    for world in WORLDS:
        food = world.expert_wants
        seen: dict[int, int] = {}
        for cell, action in lived(world, episodes.scripted(world, STEPS)):
            if cell in world.layout:
                seen[world.layout.index(cell)] = holds(world, world.contents, cell)
                if holds(world, world.contents, cell) == food:
                    assert action == EAT
                    continue
            could = {
                list(MAPS[m]).index(food)
                for m in range(6)
                if all(MAPS[m, patch] == content for patch, content in seen.items())
            }
            cued = list(MAPS[world.expert_cue]).index(food)
            goal = (
                cued
                if cued in could
                else min(could, key=lambda patch: (DISTANCE[cell, world.layout[patch]], patch))
            )
            assert_closer(cell, action, world.layout[goal])


def test_a_scripted_expert_learns_of_a_change_only_by_standing_on_it() -> None:
    for layout, expert_cue, wants in product(layouts()[::5], range(6), range(2)):
        worlds = [World(layout, contents, expert_cue, wants, 0) for contents in range(6)]
        walks = [episodes.scripted(world, STEPS) for world in worlds]
        for (one, first), (other, second) in product(zip(worlds, walks), repeat=2):
            for (cell, action), same in zip(lived(one, first), second):
                if cell in layout and holds(one, one.contents, cell) != holds(
                    other, other.contents, cell
                ):
                    break
                assert action == same


def test_an_expert_that_smells_food_goes_to_it_and_rules_out_the_rest() -> None:
    assert episodes.SMELL_REACH == 2
    for world in WITHOUT_CUE:
        actions = episodes.smells_food(world, STEPS)
        done = lived(world, actions)
        food = world.layout[list(MAPS[world.contents]).index(world.expert_wants)]
        assert done[-1] == (food, EAT)
        ruled_out: set[int] = set()
        smelled = False
        for cell, action in done[:-1]:
            smelled = smelled or DISTANCE[cell, food] <= episodes.SMELL_REACH
            if smelled:
                assert_closer(cell, action, food)
                continue
            ruled_out |= {p for p in world.layout if DISTANCE[cell, p] <= episodes.SMELL_REACH}
            target = min(
                (p for p in world.layout if p not in ruled_out),
                key=lambda p: (DISTANCE[cell, p], world.layout.index(p)),
            )
            assert_closer(cell, action, target)
        for expert_cue in range(6):
            assert episodes.smells_food(replace(world, expert_cue=expert_cue), STEPS) == actions


def test_an_expert_that_ignores_food_only_walks() -> None:
    visited = set()
    for seed in range(500):
        actions = episodes.ignores_food(STEPS, np.random.default_rng(seed))
        assert len(actions) == STEPS and not {STAY, EAT} & set(actions)  # it is always on its way
        cell = START
        for action in actions:
            cell = grid.CELLS.index(grid.move(grid.CELLS[cell], grid.ACTIONS[action]))
            visited.add(cell)
    assert visited == set(range(CELLS))


def settings(kind: str | None) -> dict:
    expert = {"accuracy": 0.7, "horizon": 9, "precision": 25.0}
    return {
        "world": {"step_cost": 0.08, "food": 4.0},
        "expert": expert if kind is None else {**expert, "kind": kind},
    }


def walks(kind: str | None, world: World) -> list[int]:
    rng = stream_rng(0, "x", "expert_actions")
    return episodes.expert_walk(settings(kind), world, STEPS, rng)


def test_the_walk_of_each_kind_of_expert() -> None:
    world = World(layouts()[0], 1, 3, RED, 0)
    uncued = replace(world, expert_cue=None)
    assert walks("scripted", world) == episodes.scripted(world, STEPS)
    assert walks("smells_food", uncued) == episodes.smells_food(uncued, STEPS)
    expected = episodes.ignores_food(STEPS, stream_rng(0, "x", "expert_actions"))
    for other in WITHOUT_CUE[::97]:
        assert walks("ignores_food", other) == expected
    assert walks(None, world) == walks("forager", world)
    with pytest.raises(ValueError, match="unknown kind of expert"):
        walks("guesses", world)
