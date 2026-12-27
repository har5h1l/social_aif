"""The update over the 72 hypotheses against listing each one."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from social_learning.agent import forager
from social_learning.env import (
    ACTIONS,
    EAT,
    NO_CUE,
    NO_PATCH,
    RED,
    STAY,
    UP,
    Observation,
    World,
    layouts,
)
from social_learning.episodes import replay as replay_library
from social_learning.episodes import walk as forage_alone
from social_learning.episodes import watched
from social_learning.expert_model import B_expert, glimpse_information, glimpse_information_parts
from social_learning.maths import ImpossibleEvidence
from tests.episodes import (
    EXPERT,
    HYPOTHESES,
    cells_of,
    draw_world,
    expert_walk,
    joint_of,
    make_learner,
    make_watcher,
    path,
    replay,
    some_layouts,
)
from tests.references import grid

ASSUMPTIONS = {
    "explains": {},
    "true belief": {"accuracy": 1.0},
    "assumes 17%": {"accuracy": 1 / 6},
    "3 steps": {"expert_horizon": 3},
    "egocentric": {"preference": "equal"},
    "egocentric true belief": {"preference": "equal", "accuracy": 1.0},
    "mind only": {"actual_accuracy": 1 / 6},
}


def check(belief, watcher):
    joint = joint_of(watcher)
    np.testing.assert_allclose(belief.joint.ravel(), joint, atol=1e-9, rtol=0)
    for index, marginal in ((0, belief.maps), (1, belief.expert_cues)):
        expected = [watcher.marginal(index).get(x, 0.0) for x in grid.MAPS]
        np.testing.assert_allclose(marginal, expected, atol=1e-9, rtol=0)
    expected = [watcher.marginal(2).get(w, 0.0) for w in grid.FOODS]
    np.testing.assert_allclose(belief.wants, expected, atol=1e-9, rtol=0)
    right = sum(p for (x, m, _), p in watcher.weights.items() if x == m)
    assert belief.cue_right == pytest.approx(right, abs=1e-9)


def check_likelihoods(learner, belief, watcher):
    rows = learner.A_expert(belief).T
    np.testing.assert_allclose(rows.sum(axis=1), 1.0, atol=1e-9)
    for row, hypothesis in zip(rows, HYPOTHESES):
        if watcher.weights.get(hypothesis, 0.0) > 0:
            expected = watcher.likelihood(hypothesis)
            np.testing.assert_allclose(
                row, [expected.get(a, 0.0) for a in grid.ACTIONS], atol=1e-9, rtol=0
            )
    predicted = watcher.predict()
    np.testing.assert_allclose(
        learner.predict_expert(belief),
        [predicted.get(a, 0.0) for a in grid.ACTIONS],
        atol=1e-9,
        rtol=0,
    )


@pytest.mark.parametrize("name", ASSUMPTIONS)
def test_update_along_episodes_of_a_softmax_expert(name):
    assumed = ASSUMPTIONS[name]
    rng = np.random.default_rng(21)
    watching = {k: v for k, v in assumed.items() if k != "horizon"}
    for layout in some_layouts(5, 21):
        world = draw_world(rng)
        walk = expert_walk(layout, world, rng)
        learner = make_learner(layout, **assumed)
        for belief, watcher, _ in replay(
            layout, world[0], walk, learner, make_watcher(layout, **watching), rng
        ):
            check(belief, watcher)
            if belief.steps_left:
                check_likelihoods(learner, belief, watcher)


def forced_walk(layout, contents, kind):
    """By hand: eat the wrong food and leave, eat and stay, or eat and walk on."""
    cells = cells_of(layout)
    world_map = grid.MAPS[contents]
    red = cells[world_map.index("red")]
    blue = cells[world_map.index("blue")]
    there = path(grid.START, red) + ["eat"]
    if kind == "eats and stays":
        rest = ["stay"] * 9
    elif kind == "eats twice":
        rest = ["eat"] * 9
    else:
        rest = path(red, blue) + ["eat"] + path(blue, grid.START) + ["stay"] * 9
    return (there + rest)[:9]


@pytest.mark.parametrize("kind", ["eats and walks on", "eats and stays", "eats twice"])
@pytest.mark.parametrize("name", ["explains", "egocentric", "egocentric true belief"])
def test_update_when_the_expert_eats(name, kind):
    assumed = ASSUMPTIONS[name]
    rng = np.random.default_rng(22)
    for layout in some_layouts(3, 22):
        contents = int(rng.integers(6))
        walk = forced_walk(layout, contents, kind)
        learner = make_learner(layout, **assumed)
        for belief, watcher, _ in replay(
            layout, contents, walk, learner, make_watcher(layout, **assumed), rng
        ):
            check(belief, watcher)
            if belief.steps_left:
                check_likelihoods(learner, belief, watcher)


def test_accuracy_one_never_holds_a_mistaken_expert():
    rng = np.random.default_rng(23)
    for layout in some_layouts(5, 23):
        world = draw_world(rng, accuracy=0.2)
        walk = expert_walk(layout, world, rng)
        learner = make_learner(layout, accuracy=1.0)
        watcher = make_watcher(layout, accuracy=1.0)
        for belief, _, _ in replay(layout, world[0], walk, learner, watcher, rng):
            joint = belief.joint.sum(axis=0)
            assert np.all(joint[~np.eye(6, dtype=bool)] == 0)


@pytest.mark.parametrize("name", ASSUMPTIONS)
def test_no_learner_meets_impossible_evidence(name):
    rng = np.random.default_rng(24)
    for layout in some_layouts(8, 24):
        for truth, horizon in ((0.7, 9), (1.0, 9), (1 / 6, 9), (0.7, 3)):
            world = draw_world(rng, truth)
            walk = expert_walk(layout, world, rng, truth, horizon)
            learner = make_learner(layout, **ASSUMPTIONS[name])
            belief = learner.infer_states(Observation(10, NO_PATCH, 9, cue=NO_CUE), learner.prior())
            for taken, action in enumerate(walk):
                seen = Observation(
                    10, NO_PATCH, 8 - taken, expert_action=grid.ACTIONS.index(action)
                )
                belief = learner.infer_states(seen, belief)
            assert belief.joint.sum() == pytest.approx(1.0, abs=1e-9)


def test_without_the_unexplained_share_it_is_plain_conditioning():
    rng = np.random.default_rng(25)
    for layout in some_layouts(4, 25):
        world = draw_world(rng)
        walk = expert_walk(layout, world, rng)
        learner = make_learner(layout, unexplained=0.0)
        watcher = make_watcher(layout, unexplained=0.0)
        belief = None
        product = None
        for belief, watcher, _ in replay(layout, world[0], walk, learner, watcher, rng, steps=0):
            product = np.exp(belief.log_q)
        for action in walk:
            number = grid.ACTIONS.index(action)
            product = product * learner.A_expert(belief)[number]
            product = product / product.sum()
            seen = Observation(10, NO_PATCH, belief.steps_left - 1, expert_action=number)
            belief = learner.infer_states(seen, belief)
            watcher.see_expert(action)
            np.testing.assert_allclose(belief.joint.ravel(), product, atol=1e-9, rtol=0)
            check(belief, watcher)


def started(learner, steps=9):
    return learner.infer_states(Observation(10, NO_PATCH, steps, cue=NO_CUE), learner.prior())


def test_evidence_made_impossible_by_hand_raises():
    layout = some_layouts(1, 26)[0]
    learner = make_learner(layout)
    with pytest.raises(ImpossibleEvidence):  # eating where there is no patch
        learner.infer_states(Observation(10, NO_PATCH, 8, expert_action=EAT), started(learner))
    strict = make_learner(layout, unexplained=0.0)
    belief = started(strict)
    everyone = np.ones(len(HYPOTHESES), dtype=bool)
    fed = replace(belief, expert_state=replace(belief.expert_state, fed=everyone))
    with pytest.raises(ImpossibleEvidence):  # a finished expert that moves, with no 1%
        strict.infer_states(Observation(10, NO_PATCH, 8, expert_action=UP), fed)
    np.testing.assert_allclose(strict.A_expert(fed).T, np.tile(np.eye(ACTIONS)[STAY], (72, 1)))
    ruled_out = replace(belief, log_q=np.full(72, -np.inf))
    with pytest.raises(ImpossibleEvidence):
        strict.infer_states(Observation(10, NO_PATCH, 8, expert_action=UP), ruled_out)


@pytest.mark.parametrize("name", ASSUMPTIONS)
def test_only_the_preference_belief_changes_between_episodes(name):
    rng = np.random.default_rng(27)
    learner = make_learner(some_layouts(1, 27)[0], **ASSUMPTIONS[name])
    assumptions, traits = learner.assumptions, learner.assumptions.expert
    p_red = 0.5
    for layout in some_layouts(3, 27):
        learner = learner.begin(layout)
        world = draw_world(rng)
        walk = expert_walk(layout, world, rng)
        watching = dict(ASSUMPTIONS[name], p_red=p_red)
        for belief, watcher, _ in replay(
            layout, world[0], walk, learner, make_watcher(layout, **watching), rng
        ):
            check(belief, watcher)
        learner = learner.learn(belief)
        p_red = watcher.marginal(2).get("red", 0.0)
        np.testing.assert_allclose(np.exp(learner.log_wants), [p_red, 1 - p_red], atol=1e-9)
        assert (learner.assumptions, learner.assumptions.expert) == (assumptions, traits)
        if assumptions.preference == "equal":
            assert p_red == pytest.approx(1.0, abs=1e-12)
            assert np.exp(learner.log_wants)[1] == 0
    assert learner.model.wants == RED


def swapped(hypothesis):
    other = {"red": "blue", "blue": "red", "empty": "empty"}
    x, m, w = hypothesis
    return tuple(other[c] for c in x), tuple(other[c] for c in m), other[w]


@pytest.mark.parametrize("unexplained", [0.0, 0.01])
def test_opposite_worlds_give_every_walk_the_same_probability(unexplained):
    partner = [HYPOTHESES.index(swapped(h)) for h in HYPOTHESES]
    rng = np.random.default_rng(28)
    for layout in some_layouts(6, 28):
        cells = cells_of(layout)
        learner = make_learner(layout, unexplained=unexplained)
        for draw in range(8):
            if draw % 2:
                walk = expert_walk(layout, draw_world(rng), rng)
            else:  # any possible moves, whoever would make them
                walk, cell = [], grid.START
                for _ in range(9):
                    walk.append(str(rng.choice(grid.allowed(cells, cell))))
                    cell = grid.move(cell, walk[-1])
            belief = started(learner)
            probability = np.ones(72)
            for action in walk:
                number = grid.ACTIONS.index(action)
                probability *= learner.A_expert(belief)[number]
                after = B_expert(layout, belief.expert_state, number)
                belief = replace(belief, expert_state=after, steps_left=belief.steps_left - 1)
            np.testing.assert_allclose(probability, probability[partner], rtol=1e-9, atol=1e-300)


def test_watching_alone_never_settles_what_the_expert_wants():
    rng = np.random.default_rng(29)
    for layout in some_layouts(5, 29):
        walk = expert_walk(layout, draw_world(rng), rng)
        learner = make_learner(layout)
        belief = started(learner)
        for taken, action in enumerate(walk):
            seen = Observation(10, NO_PATCH, 8 - taken, expert_action=grid.ACTIONS.index(action))
            belief = learner.infer_states(seen, belief)
            np.testing.assert_allclose(belief.wants, [0.5, 0.5], atol=1e-9)


def test_a_learner_told_what_the_expert_wants_is_certain_of_it():
    learner = make_learner(some_layouts(1, 30)[0], preference="given")
    with pytest.raises(ImpossibleEvidence):  # it has no belief until it is told
        learner.infer_states(Observation(10, NO_PATCH, 9, cue=0), learner.prior())
    for wants in (0, 1):
        belief = started(learner.told(wants))
        np.testing.assert_allclose(belief.wants, np.eye(2)[wants], atol=1e-12)
        assert belief.wants[1 - wants] == 0
        np.testing.assert_allclose(belief.maps, 1 / 6)


# ---- Mind only: the expert's cue says nothing about the map ----


def watched_beliefs(learner, actions):
    """The learner's beliefs before each of the expert's actions and after the last."""
    seen = [(None, o) for o in watched(NO_CUE, actions, 9)]
    return [step.belief for step in replay_library(learner, seen)[0]]


def every_world(count, seed):
    """Every map, cue and want on some layouts, with the walk of the usual expert there."""
    rng = np.random.default_rng(seed)
    for layout in some_layouts(count, seed):
        for contents, expert_cue, wants in product(range(6), range(6), range(2)):
            world = World(layout, contents, expert_cue, wants, NO_CUE)
            yield layout, forage_alone(forager(layout, wants, EXPERT), world, 9, rng)


def test_mind_only_is_full_inference_about_the_expert_until_it_reaches_a_patch():
    map_gap = prediction_gap = 0.0
    for layout, actions in every_world(4, 31):
        full, mind = make_learner(layout), make_learner(layout, actual_accuracy=1 / 6)
        for one, other in zip(watched_beliefs(full, actions), watched_beliefs(mind, actions)):
            gap = np.abs(full.predict_expert(one) - mind.predict_expert(other)).max()
            if one.expert_state.visited:
                prediction_gap = max(prediction_gap, gap)
                continue
            assert gap <= 1e-12
            np.testing.assert_allclose(
                one.joint.sum(axis=1), other.joint.sum(axis=1), atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(other.maps, 1 / 6, atol=1e-12, rtol=0)
            map_gap = max(map_gap, np.abs(one.maps - other.maps).max())
    assert map_gap > 0.01 and prediction_gap > 0.01


def test_an_actual_accuracy_equal_to_the_accuracy_is_full_inference():
    for layout, actions in every_world(2, 32):
        full = make_learner(layout)
        stated = make_learner(layout, actual_accuracy=0.7)
        for one, other in zip(watched_beliefs(full, actions), watched_beliefs(stated, actions)):
            np.testing.assert_allclose(one.joint, other.joint, atol=1e-12, rtol=0)


# ---- The information of a glimpse ----


def glimpse_by_listing(
    layout, contents: int, p_red: float, accuracy: float
) -> tuple[float, float, float]:
    """For three actions of the reference's expert on a known map: I(wants, cue ; actions),
    I(wants ; actions) and I(cue ; actions | wants), each from the listed joint."""
    cells = cells_of(layout)
    truth = grid.MAPS[contents]
    joint = {}
    for expert_cue in grid.MAPS:
        for wants, share in (("red", p_red), ("blue", 1 - p_red)):
            weight = share * grid.cue_likelihood(expert_cue, truth, accuracy)
            paths = [((), 1.0, grid.START, frozenset(), False)]
            for t in range(3):
                longer = []
                for done, p, cell, visited, fed in paths:
                    policy = grid.expert_policy(
                        cells, (truth, expert_cue, wants), cell, visited, fed, t, 0.7, 9
                    )
                    options = grid.allowed(cells, cell)
                    for action in options:
                        q = 0.99 * policy.get(action, 0.0) + 0.01 / len(options)
                        ate = action == "eat" and grid.holds(cells, truth, cell) == wants
                        to = grid.move(cell, action)
                        been = visited | {to} if to in cells else visited
                        longer.append(((*done, action), p * q, to, been, fed or ate))
                paths = longer
            for seen in paths:
                joint[seen[0], expert_cue, wants] = weight * seen[1]

    def summed(*keep):
        totals = {}
        for key, p in joint.items():
            kept = tuple(key[i] for i in keep)
            totals[kept] = totals.get(kept, 0.0) + p
        return totals

    outcome, hidden, wanted, both = summed(0), summed(1, 2), summed(2), summed(0, 2)
    total = sum(
        p * np.log(p / outcome[path,] / hidden[expert_cue, wants])
        for (path, expert_cue, wants), p in joint.items()
    )
    about_wants = sum(
        p * np.log(p / outcome[path,] / wanted[wants,]) for (path, wants), p in both.items()
    )
    about_cue = sum(
        p * np.log(p * wanted[wants,] / both[path, wants] / hidden[expert_cue, wants])
        for (path, expert_cue, wants), p in joint.items()
    )
    return total, about_wants, about_cue


@pytest.mark.parametrize("accuracy", [None, 1 / 6])
@pytest.mark.parametrize("p_red", [0.5, 0.9])
def test_the_information_of_a_glimpse_and_its_parts_match_a_listing(p_red, accuracy):
    learner = make_learner(layouts()[0], accuracy=0.7, actual_accuracy=accuracy)
    learner = replace(learner, log_wants=np.log([p_red, 1 - p_red]))
    for number in (5, 100, 250):
        layout, contents = layouts()[number // 6], number % 6
        total, wants, cue = glimpse_by_listing(layout, contents, p_red, accuracy or 0.7)
        value = glimpse_information(
            learner.assumptions, np.exp(learner.log_wants), layout, contents, 3, 9
        )
        parts = glimpse_information_parts(
            learner.assumptions, np.exp(learner.log_wants), layout, contents, 3, 9
        )
        assert value == pytest.approx(total, abs=1e-9)
        assert parts == pytest.approx((wants, cue), abs=1e-9)
        assert sum(parts) == pytest.approx(value, abs=1e-12)
