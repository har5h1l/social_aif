"""The forager as a pymdp agent: its beliefs, its softmax, and what limits it."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from social_learning.agent import forager
from social_learning.env import (
    BLUE,
    NO_CUE,
    RED,
    ForagingEnv,
    layouts,
)
from social_learning.maths import choose, softmax
from social_learning.model import MEAL, Traits, forager_model
from social_learning.planning import KNOWN_AFTER, action_values, plan_alone
from tests.episodes import EXPERT, ME, cells_of, path, some_layouts
from tests.references import grid

LAYOUT = some_layouts(1, 1)[0]


def walk_to(agent, contents, cue, targets):
    """Update through pymdp's own B while walking to the targets; yields belief and what was seen."""
    cells = cells_of(LAYOUT)
    world = ForagingEnv(LAYOUT, contents, wants=agent.model.wants, cue=cue, steps=30)
    belief = agent.infer_states(world.reset(), agent.prior())
    cell, visited = grid.START, frozenset()
    yield belief, cell, visited
    for target in targets:
        for action in path(cell, target):
            number = grid.ACTIONS.index(action)
            prior = agent.update_empirical_prior(number, belief)
            belief = agent.infer_states(world.step(number), prior)
            cell = grid.shifted(cell, action)
            visited = visited | ({cell} & set(cells))
            yield belief, cell, visited


@pytest.mark.parametrize("traits", [EXPERT, ME], ids=["expert", "alone"])
def test_pymdp_beliefs_are_exact(traits):
    agent = forager(LAYOUT, RED, traits)
    cells = cells_of(LAYOUT)
    cues = range(6) if traits is EXPERT else [NO_CUE]
    for cue in cues:
        for contents in range(6):
            for first, second in [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]:
                steps = walk_to(agent, contents, cue, [cells[first], cells[second]])
                for belief, cell, visited in steps:
                    if cue == NO_CUE:
                        expected = (1 / 6,) * 6
                    else:
                        expected = grid.cue_belief(grid.MAPS[cue], traits.accuracy)
                    for patch in sorted(visited):
                        content = grid.holds(cells, grid.MAPS[contents], patch)
                        expected = grid.seen(cells, expected, patch, content)
                    np.testing.assert_allclose(belief.maps, expected, atol=1e-9, rtol=0)
                    mask = sum(1 << cells.index(patch) for patch in visited)
                    assert belief.known == KNOWN_AFTER[contents, mask]
                    where = np.asarray(belief.qs[1]).reshape(-1)
                    assert grid.CELLS[int(where.argmax())] == cell
                    assert where.max() == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("cue", range(6))
def test_action_values_and_probabilities_from_pymdp_beliefs(cue):
    agent = forager(LAYOUT, BLUE, EXPERT)
    cells = cells_of(LAYOUT)
    contents = (cue + 1) % 6
    targets = [cells[cue % 3], cells[(cue + 1) % 3]]
    for taken, (belief, cell, visited) in enumerate(walk_to(agent, contents, cue, targets)):
        steps = max(9 - taken, 1)
        belief = replace(belief, steps_left=steps)
        q_pi, values = agent.infer_policies(belief)
        expected_belief = grid.cue_belief(grid.MAPS[cue], 0.7)
        for patch in sorted(visited):
            content = grid.holds(cells, grid.MAPS[contents], patch)
            expected_belief = grid.seen(cells, expected_belief, patch, content)
        expected = grid.forager_q(cells, "blue", cell, expected_belief, steps)
        check_values(values, expected)
        probabilities = grid.softmax(expected, 25.0)
        np.testing.assert_allclose(
            q_pi, [probabilities.get(a, 0.0) for a in grid.ACTIONS], atol=1e-9, rtol=0
        )


@pytest.mark.parametrize(
    "traits", [EXPERT, ME, Traits(1.0, 3, 25.0)], ids=["expert", "alone", "certain, 3 steps"]
)
@pytest.mark.parametrize("wants", [RED, BLUE])
def test_looked_up_values_equal_the_planner(traits, wants):
    agent = forager(LAYOUT, wants, traits)
    cells = cells_of(LAYOUT)
    for cue in range(6):
        contents = cue if traits.accuracy == 1 else (cue + 1) % 6
        targets = [cells[cue % 3], cells[(cue + 1) % 3], cells[(cue + 2) % 3]]
        for taken, (belief, _, _) in enumerate(walk_to(agent, contents, cue, targets)):
            belief = replace(belief, steps_left=max(9 - taken, 1))
            ahead = min(traits.horizon, belief.steps_left)
            maps = np.where(belief.maps > 1e-9, belief.maps, 0)  # without pymdp's clipping
            planned = plan_alone(agent.model, belief.cell, maps, ahead)
            _, values = agent.infer_policies(belief)
            np.testing.assert_allclose(values, planned, atol=1e-12, rtol=0)


def check_values(values, expected):
    assert [a for a, v in zip(grid.ACTIONS, values) if np.isfinite(v)] == list(expected)
    np.testing.assert_allclose(
        [v for v in values if np.isfinite(v)], list(expected.values()), atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("cue", range(6))
def test_softmax_is_pymdps_rule(cue):
    agent = forager(LAYOUT, RED, EXPERT)
    world = ForagingEnv(LAYOUT, 0, wants=RED, cue=cue, steps=9)
    belief = agent.infer_states(world.reset(), agent.prior())
    q_pi, neg_efe = agent.pymdp.infer_policies(belief.qs)
    ours = softmax(np.asarray(neg_efe, dtype=np.float64), 25.0)
    np.testing.assert_allclose(ours, np.asarray(q_pi), atol=1e-9, rtol=0)
    exact = jax.nn.softmax(25.0 * neg_efe)
    np.testing.assert_allclose(ours, np.asarray(exact), atol=1e-9, rtol=0)


def test_choose_follows_the_cumulative_probabilities():
    probabilities = np.array([0.0, 0.25, 0.0, 0.75, 0.0, 0.0])
    assert [choose(probabilities, u) for u in (0.0, 0.2499, 0.25, 0.9999)] == [1, 1, 3, 3]


def test_forager_reads_c():
    step, meal, _ = np.asarray(forager(LAYOUT, RED, EXPERT).pymdp.C[MEAL])[0]
    assert meal - step == pytest.approx(4.0)
    assert step == pytest.approx(-0.08, abs=1e-12)


@pytest.mark.parametrize("wants", [RED, BLUE])
@pytest.mark.parametrize("traits", [EXPERT, ME], ids=["expert", "alone"])
def test_the_model_is_made_of_distributions(traits, wants):
    model = forager_model(LAYOUT, wants, traits)
    for array in (*model.A, *model.B, *(prior[:, None] for prior in model.D)):
        assert array.min() >= 0
        np.testing.assert_allclose(array.sum(axis=0), 1.0, atol=1e-12, rtol=0)


def library_success(layout):
    """Exact probability that the library's *alone* finds red."""
    values = action_values(layout, ME)[RED, 0]  # every cued map of accuracy 1/6 is uniform
    table = softmax(values, ME.gamma)
    cells = cells_of(layout)
    cache = {}

    def chance(cell, belief, steps):
        if steps == 0:
            return 0.0
        key = (cell, belief, steps)
        if key not in cache:
            possible = [x for x, p in zip(grid.MAPS, belief) if p > 0]
            visited = 0
            for patch, place in enumerate(cells):
                if len({x[patch] for x in possible}) == 1:
                    visited |= 1 << patch
            known = KNOWN_AFTER[grid.MAPS.index(possible[0]), visited]
            row = table[steps - 1, known, grid.CELLS.index(cell)]
            total = 0.0
            for action, probability in zip(grid.ACTIONS, row):
                if probability == 0:
                    continue
                target = grid.move(cell, action)
                for content, p in grid.content_probabilities(cells, belief, target).items():
                    if action == "eat" and content == "red":
                        total += probability * p
                        continue
                    after = belief if content is None else grid.seen(cells, belief, target, content)
                    total += probability * p * chance(target, after, steps - 1)
            cache[key] = total
        return cache[key]

    return chance(grid.START, (1 / 6,) * 6, 9)


def test_alone_succeeds_at_most_two_times_in_three():
    chances = [library_success(layout) for layout in layouts()]
    assert max(chances) <= 2 / 3 + 1e-9
    for layout, chance in list(zip(layouts(), chances))[::16]:
        assert chance == pytest.approx(
            grid.success(cells_of(layout), grid.START, (1 / 6,) * 6, 9), abs=1e-9
        )
