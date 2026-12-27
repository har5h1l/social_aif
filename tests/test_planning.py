"""The planner against the recursive reference, pymdp's planner and every listed plan."""

from contextlib import contextmanager
from dataclasses import replace

import jax
import numpy as np
import pytest
from pymdp.planning.si import si_policy_search

from social_learning.agent import forager
from social_learning.env import BLUE, RED, ForagingEnv
from social_learning.expert_model import imagined_moves
from social_learning.maths import best_action, softmax
from social_learning.model import Traits, forager_model
from social_learning.planning import KNOWN_AFTER, action_values, plan
from tests.episodes import (
    HYPOTHESES,
    cells_of,
    draw_world,
    expert_walk,
    make_learner,
    make_watcher,
    replay,
    some_layouts,
)
from tests.references import grid


def check_values(values, expected, atol=1e-9):
    assert [a for a, v in zip(grid.ACTIONS, values) if np.isfinite(v)] == list(expected)
    np.testing.assert_allclose(
        [v for v in values if np.isfinite(v)], list(expected.values()), atol=atol, rtol=0
    )


def sample_states(layout, rng, count, horizon):
    """(steps, true map, visited patches, cell) that an agent can be in."""
    cells = cells_of(layout)
    for _ in range(count):
        contents = int(rng.integers(6))
        cell = grid.CELLS[rng.integers(21)]
        visited = int(rng.integers(8))
        if cell in cells:
            visited |= 1 << cells.index(cell)
        yield int(rng.integers(1, horizon + 1)), contents, visited, cell


def restricted(cells, belief, contents, visited):
    for patch, cell in enumerate(cells):
        if visited >> patch & 1:
            belief = grid.seen(cells, belief, cell, grid.MAPS[contents][patch])
    return belief


@pytest.mark.parametrize(
    "seed, accuracy",
    [(2, 0.7), (3, 1 / 6), (6, 1.0)],
)
def test_forager_values_in_every_sampled_state(seed, accuracy):
    layout = some_layouts(1, seed)[0]
    cells = cells_of(layout)
    starts = [grid.cue_belief(m, accuracy) for m in grid.MAPS]
    for wants in (RED, BLUE):
        table = action_values(layout, Traits(accuracy, 9, 25.0))[wants]
        rng = np.random.default_rng(seed + wants)
        for steps, contents, visited, cell in sample_states(layout, rng, 250, 9):
            cue = contents if accuracy == 1 else int(rng.integers(6))
            belief = restricted(cells, starts[cue], contents, visited)
            values = table[cue, steps - 1, KNOWN_AFTER[contents, visited], grid.CELLS.index(cell)]
            expected = grid.forager_q(cells, grid.FOODS[wants], cell, belief, steps)
            check_values(values, expected)


def test_large_gamma_gives_the_best_action_expert():
    layout = some_layouts(1, 7)[0]
    table = action_values(layout, Traits(0.7, 9, 25.0))[RED, :6]  # one row per cued map
    reached = table[:, :, 0]  # nothing known: reachable for every cue
    finite = np.where(np.isfinite(reached), reached, -np.inf)
    top = finite.max(axis=-1, keepdims=True)
    tied = finite >= top - 1e-10
    second = np.where(tied, -np.inf, finite).max(axis=-1)
    clear = top[..., 0] - second > 1e-4
    probabilities = softmax(finite, 1e7)
    assert clear.sum() > 100
    assert np.all(probabilities[clear][~tied[clear]] < 1e-12)
    on_best = np.where(tied, probabilities, 0.0).sum(axis=-1)
    np.testing.assert_allclose(on_best[clear], 1.0, rtol=0, atol=1e-6)
    chosen = best_action(finite)
    np.testing.assert_array_equal(chosen, tied.argmax(axis=-1))


@contextmanager
def single_precision():
    """pymdp 1.0.4's tree search only runs in 32-bit: its prune penalty is a float32."""
    jax.config.update("jax_enable_x64", False)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", True)


def single(leaf):
    if isinstance(leaf, jax.Array) and leaf.dtype == np.float64:
        return leaf.astype(np.float32)
    return leaf


def root_values(tree):
    """The value of each first action in pymdp's planning tree."""
    children = np.asarray(tree.children_indices[0])
    scores = np.asarray(tree.neg_efe[0, :, 0])
    probabilities = np.asarray(tree.children_probs[0])
    root = 0
    values = {}
    for node in children[root]:
        if node < 0:
            continue
        action = int(np.asarray(tree.policy[0, node])[0])
        total = scores[node]
        for child, p in zip(children[node], probabilities[node]):
            if child >= 0:
                total += p * scores[child]
        values[action] = total
    return values


def test_pymdp_planner_equals_the_softmax_reference():
    layout = some_layouts(1, 8)[0]
    cells = cells_of(layout)
    agent = forager(layout, RED, Traits(0.7, 9, 25.0))
    for horizon, cues in ((2, range(6)), (3, range(3)), (4, [1])):
        search = si_policy_search(
            horizon=horizon,
            max_nodes=4000 if horizon < 4 else 30000,
            max_branching=8,
            policy_prune_threshold=-1,
            observation_prune_threshold=1e-10,
            entropy_stop_threshold=-1,
            gamma=25,
        )
        for cue in cues:
            world = ForagingEnv(layout, cue, wants=RED, cue=cue, steps=9)
            belief = agent.infer_states(world.reset(), agent.prior())
            cell = grid.START
            expected_belief = grid.cue_belief(grid.MAPS[cue], 0.7)
            for action in ("up", "up", "right")[: cue % 4]:
                number = grid.ACTIONS.index(action)
                prior = agent.update_empirical_prior(number, belief)
                belief = agent.infer_states(world.step(number), prior)
                cell = grid.shifted(cell, action)
                content = grid.holds(cells, grid.MAPS[cue], cell)
                if content is not None:
                    expected_belief = grid.seen(cells, expected_belief, cell, content)
            with single_precision():
                _, info = search(
                    jax.tree_util.tree_map(single, agent.pymdp), [single(q) for q in belief.qs]
                )
                found = root_values(info["tree"])
            expected = grid.forager_q(cells, "red", cell, expected_belief, horizon, pymdp=True)
            for number, action in enumerate(grid.ACTIONS):
                value = expected.get(action, expected["stay"])
                assert found[number] == pytest.approx(value, abs=4e-6)


def states(seed, count, steps=(0, 6), **assumed):
    """Decisions of a watching learner: the library's belief and the reference's, side by side."""
    rng = np.random.default_rng(seed)
    watching = {k: v for k, v in assumed.items() if k in ("preference", "accuracy")}
    watching.update({k: v for k, v in assumed.items() if k == "expert_horizon"})
    for layout in some_layouts(count, seed):
        world = draw_world(rng)
        walk = expert_walk(layout, world, rng)
        stop = int(rng.integers(*steps))
        learner = make_learner(layout, **assumed)
        watcher = make_watcher(layout, **watching)
        *_, (belief, watcher, where) = replay(
            layout, world[0], walk, learner, watcher, rng, steps=stop
        )
        yield learner, belief, watcher


def with_traits(learner, **changes):
    traits = replace(learner.model.traits, **changes)
    return replace(learner, model=forager_model(learner.model.layout, RED, traits))


@pytest.mark.parametrize("curious", [True, False])
def test_watching_values_at_short_look_aheads(curious):
    for index, (learner, belief, watcher) in enumerate(states(11, 6, social_curiosity=curious)):
        depth = 1 + index % 4
        depth = min(depth, belief.steps_left)
        _, values = with_traits(learner, horizon=depth).infer_policies(belief)
        check_values(values, grid.Planner(watcher, depth, curious).q())


@pytest.mark.parametrize(
    "assumed",
    [
        {"accuracy": 1 / 6},
        {"accuracy": 1.0},
        {"expert_horizon": 3},
        {"preference": "equal"},
        {"preference": "equal", "accuracy": 1.0},
    ],
    ids=["17%", "100%", "3 steps", "egocentric", "egocentric true belief"],
)
def test_watching_values_under_each_assumption(assumed):
    for learner, belief, watcher in states(12, 6, **assumed):
        depth = min(4, belief.steps_left)
        _, values = with_traits(learner, horizon=depth).infer_policies(belief)
        check_values(values, grid.Planner(watcher, depth).q())


@pytest.mark.parametrize("seed, step", [(13, 0), (14, 1), (15, 3)])
def test_watching_values_to_the_end_of_the_episode(seed, step):
    ((learner, belief, watcher),) = states(seed, 1, steps=(step, step + 1))
    depth = belief.steps_left
    assert depth == 9 - step
    q_pi, values = learner.infer_policies(belief)
    expected = grid.Planner(watcher, depth).q()
    check_values(values, expected)
    np.testing.assert_allclose(
        q_pi,
        [grid.softmax(expected, 25.0).get(a, 0.0) for a in grid.ACTIONS],
        atol=1e-7,
        rtol=0,
    )


def test_imagined_expert_moves():
    for learner, belief, watcher in states(16, 8):
        ahead = belief.steps_left
        paths = imagined_moves(
            learner.model.layout, learner.assumptions.expert, belief.expert_state, ahead
        )
        for index, hypothesis in enumerate(HYPOTHESES):
            if watcher.weights[hypothesis] > 0:
                imagined = watcher.imagined_walk(hypothesis, ahead)
                assert tuple(grid.ACTIONS[a] for a in paths[index]) == imagined


@pytest.mark.parametrize(
    "depth, assumed",
    [(1, {}), (2, {}), (2, {"social_curiosity": False}), (3, {"accuracy": 1.0})],
)
def test_a_planner_with_very_high_precision_finds_the_best_listed_plan(depth, assumed):
    checked = 0
    for learner, belief, watcher in states(17, 8, steps=(0, 5), **assumed):
        planner = grid.Planner(watcher, depth, assumed.get("social_curiosity", True))
        try:
            listed = planner.brute_q(limit=1500)
        except OverflowError:
            continue
        _, values = with_traits(learner, horizon=depth, gamma=1e8).infer_policies(belief)
        check_values(values, listed)
        checked += 1
        if checked == 3:
            break
    assert checked >= 2


def test_social_curiosity_adds_the_information_about_the_expert():
    for learner, belief, watcher in states(18, 10):
        me = forager_model(learner.model.layout, RED, Traits(1 / 6, 1, 25.0))
        without, curious = (
            replace(learner, model=me, social_curiosity=on).infer_policies(belief)[1]
            for on in (False, True)
        )
        planner = grid.Planner(watcher, 1)
        alive = tuple(planner.weights)
        for index, action in enumerate(grid.ACTIONS):
            if not np.isfinite(without[index]):
                continue
            social = curious[index] - without[index]
            if planner.eats_red(planner.cell, action, alive):
                assert social == 0
                continue
            target = grid.move(planner.cell, action)
            environmental, expected, total = planner.information(0, target, alive)
            found = [without[index] + grid.STEP_COST, social, curious[index] + grid.STEP_COST]
            np.testing.assert_allclose(found, [environmental, expected, total], atol=1e-9, rtol=0)
            assert environmental >= -1e-12 and expected >= -1e-12


def test_without_look_ahead_on_the_expert_only_the_map_belief_is_used():
    for learner, belief, watcher in states(19, 6, foresee=False):
        _, values = learner.infer_policies(belief)
        marginal = watcher.marginal(0)
        maps = tuple(marginal.get(x, 0.0) for x in grid.MAPS)
        expected = grid.forager_q(watcher.layout, "red", watcher.cell, maps, belief.steps_left)
        check_values(values, expected)


def test_plan_takes_one_hypothesis_per_map_when_nobody_is_watched():
    layout = some_layouts(1, 21)[0]
    belief = grid.cue_belief(grid.MAPS[2], 0.7)
    values = plan(
        forager_model(layout, RED, Traits(0.7, 9, 25.0)),
        grid.CELLS.index(grid.START),
        np.array(belief),
        np.arange(6),
        np.zeros((6, 9), dtype=np.int64),
        curious=True,
    )
    expected = grid.forager_q(cells_of(layout), "red", grid.START, belief, 9)
    check_values(values, expected)
