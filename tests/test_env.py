"""The grid, the layouts and the environment against a separate enumeration."""

import numpy as np
import pytest

from social_learning import env
from tests.episodes import cells_of
from tests.references import grid


def test_cells_and_start():
    assert env.CELLS == len(grid.CELLS) == 21
    assert grid.CELLS[env.START] == grid.START == (2, 2)


def test_maps_are_the_six_fillings_in_the_reference_order():
    names = {env.RED: "red", env.BLUE: "blue", env.EMPTY: "empty"}
    assert tuple(tuple(names[int(c)] for c in row) for row in env.MAPS) == grid.MAPS


def test_layouts_are_the_72_and_the_48():
    every = [cells_of(layout) for layout in env.layouts(all_checkable=True)]
    task = [cells_of(layout) for layout in env.layouts()]
    assert (len(every), len(task)) == (72, 48)
    assert set(every) == set(grid.all_layouts())
    assert set(task) == set(grid.task_layouts())


def test_distances():
    for a, source in enumerate(grid.CELLS):
        for b, target in enumerate(grid.CELLS):
            assert env.DISTANCE[a, b] == grid.distances(source)[target]


def test_allowed_actions_and_moves():
    for layout in env.layouts(all_checkable=True):
        for cell in range(env.CELLS):
            expected = grid.allowed(cells_of(layout), grid.CELLS[cell])
            mask = env.allowed(layout, cell)
            assert tuple(a for a, ok in zip(grid.ACTIONS, mask) if ok) == expected
    for cell, square in enumerate(grid.CELLS):
        for action, name in enumerate(grid.ACTIONS[: env.EAT]):
            if env.CAN_MOVE[cell, action]:
                assert grid.CELLS[env.MOVE_TO[cell, action]] == grid.shifted(square, name)
            else:
                assert env.MOVE_TO[cell, action] == cell


@pytest.mark.parametrize("seed", range(4))
def test_episodes_follow_the_reference_transitions(seed):
    rng = np.random.default_rng(seed)
    codes = {"red": env.RED, "blue": env.BLUE, "empty": env.EMPTY, None: env.NO_PATCH}
    for _ in range(100):
        layout = env.layouts()[rng.integers(48)]
        cells = cells_of(layout)
        contents, wants = int(rng.integers(6)), int(rng.integers(2))
        world = env.ForagingEnv(layout, contents, wants=wants, cue=env.NO_CUE, steps=9)
        first = world.reset()
        assert (first.cell, first.patch, first.steps_left) == (env.START, env.NO_PATCH, 9)
        cell, taken = grid.START, 0
        while not world.done:
            action = str(rng.choice(grid.allowed(cells, cell)))
            expert = int(rng.integers(6))
            seen = world.step(grid.ACTIONS.index(action), expert)
            content = grid.holds(cells, grid.MAPS[contents], cell)
            fed = action == "eat" and content == grid.FOODS[wants]
            cell, taken = grid.move(cell, action), taken + 1
            assert grid.CELLS[seen.cell] == cell
            assert seen.patch == codes[grid.holds(cells, grid.MAPS[contents], cell)]
            assert seen.steps_left == 9 - taken
            assert seen.finished == fed
            assert seen.expert_action == (None if fed else expert)
            assert world.done == (fed or taken == 9)
        with pytest.raises(ValueError):
            world.step(env.STAY)


def test_impossible_actions_raise():
    world = env.ForagingEnv(env.layouts()[0], 0, wants=env.RED, cue=env.NO_CUE, steps=9)
    world.reset()
    with pytest.raises(ValueError):
        world.step(env.EAT)
