"""The learners that do not explain the expert, and building any learner from a config."""

from __future__ import annotations

import numpy as np
import pytest

from social_learning.baselines import CountsColours, ReadsReactions
from social_learning.env import (
    DISTANCE,
    EAT,
    EMPTY,
    MAPS,
    MOVE_TO,
    NO_PATCH,
    RED,
    START,
    Observation,
    layouts,
)
from social_learning.episodes import watched
from social_learning.learners import make_learner
from social_learning.model import CUE, FED, FIRST, HUNGRY, MEAL, Traits, forager_model
from tests.episodes import ME, cells_of, draw_world, expert_walk, some_layouts
from tests.references import grid

LAYOUT = layouts()[0]


def route(source: int, target: int) -> list[int]:
    """Actions of one shortest path."""
    actions = []
    while source != target:
        action = int(np.argmin(DISTANCE[MOVE_TO[source], target]))
        actions.append(action)
        source = int(MOVE_TO[source, action])
    return actions


# ---- Reads reactions ----


def test_reads_reactions_matches_its_48_hypotheses_listed_one_by_one() -> None:
    """Includes patches the learner checks after the expert's visit, and what carries over."""
    rng = np.random.default_rng(11)
    learner = ReadsReactions.new(forager_model(LAYOUT, RED, ME))
    habit = None
    for layout in some_layouts(12, seed=4):
        cells, world = cells_of(layout), draw_world(rng)
        learner = learner.begin(layout)
        belief = learner.infer_states(
            Observation(START, NO_PATCH, 9, cue=world[0]), learner.prior()
        )
        trace, checks, cell = [], [], grid.START
        for t, name in enumerate(expert_walk(layout, world, rng)):
            cell = grid.move(cell, name)
            trace.append((cell, name == "eat"))
            mine, patch = START, NO_PATCH
            if t in (4, 7):
                index = int(rng.integers(3))
                mine, patch = layout[index], int(MAPS[world[0], index])
                checks.append((cells[index], grid.CONTENTS[patch]))
            seen = Observation(mine, patch, 8 - t, expert_action=grid.ACTIONS.index(name))
            belief = learner.infer_states(seen, belief)
            expected = grid.reads_belief(cells, grid.visits(cells, trace), checks, habit)
            table = np.array(list(expected.values())).reshape(6, 2, 4)
            np.testing.assert_allclose(np.exp(belief.log_q), table, atol=1e-9)
        learner = learner.learn(belief)
        habit = {
            (colour, slip): table[:, i, j].sum()
            for i, colour in enumerate(grid.FOODS)
            for j, slip in enumerate(grid.SLIPS)
        }


def test_later_eats_and_an_open_visit_give_no_evidence() -> None:
    learner = ReadsReactions.new(forager_model(LAYOUT, RED, ME))
    belief = learner.infer_states(Observation(START, NO_PATCH, 9, cue=0), learner.prior())
    for action in route(START, LAYOUT[0]):
        belief = learner.infer_states(Observation(START, NO_PATCH, 8, expert_action=action), belief)
    np.testing.assert_allclose(belief.maps, 1 / 6)  # it has arrived, and nothing more
    eats = Observation(START, NO_PATCH, 5, expert_action=EAT)
    once = learner.infer_states(eats, belief)
    np.testing.assert_array_equal(learner.infer_states(eats, once).log_q, once.log_q)
    assert once.maps[MAPS[:, 0] == EMPTY].sum() < 1 / 3


# ---- Counts colours ----


def test_counts_colours_predicts_shortest_paths_to_the_colour_eaten_most() -> None:
    contents = 0  # red, blue, empty: nearest patch first
    for eaten, targets in {(1, 0): [0], (0, 2): [1], (1, 1): [0, 1]}.items():
        learner = CountsColours(LAYOUT, eaten)
        belief = learner.infer_states(watched(contents, [], 9)[0], learner.prior())
        expected = np.zeros((len(targets), 6))
        for row, target in enumerate(targets):
            closer = DISTANCE[MOVE_TO[START], LAYOUT[target]] < DISTANCE[START, LAYOUT[target]]
            expected[row, :5] = closer / closer.sum()
        np.testing.assert_allclose(learner.predict_expert(belief), expected)
        assert (
            belief.wants.tolist() == [float(0 in targets), float(1 in targets)] or len(targets) == 2
        )


def test_counts_colours_expects_eating_at_the_patch_and_counts_what_was_eaten() -> None:
    learner = CountsColours(LAYOUT)
    actions = [*route(START, LAYOUT[0]), EAT]
    belief = learner.prior()
    for seen in watched(0, actions, 9)[:-1]:
        belief = learner.infer_states(seen, belief)
    assert learner.predict_expert(belief)[:, EAT].tolist() == [1.0, 0.0]  # red is here, blue is not
    last = watched(0, actions, 9)[-1]
    assert learner.learn(learner.infer_states(last, belief)).eaten == (1, 0)


# ---- Building learners ----


def settings() -> dict:
    learner = {
        "accuracy": 1 / 6,
        "horizon": 8,
        "precision": 25.0,
        "social_curiosity": True,
        "unexplained": 0.01,
    }
    return {"world": {"step_cost": 0.08, "food": 2.0}, "learner": learner}


EXPLAINS = {
    "name": "x",
    "kind": "explains",
    "preference": "inferred",
    "accuracy": 0.7,
}


def test_an_unknown_kind_of_learner_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown kind"):
        make_learner({"name": "x", "kind": "guesses"}, settings())
    alone = make_learner({"name": "x", "kind": "alone"}, settings())
    assert alone.model.traits == Traits(1 / 6, 8, 25.0, food=2.0)


def test_the_world_says_what_food_is_worth_to_both_agents() -> None:
    learner = make_learner(EXPLAINS, settings())
    for model in (learner.model, forager_model(LAYOUT, RED, learner.assumptions.expert)):
        assert model.C[MEAL][FED] - model.C[MEAL][HUNGRY] == pytest.approx(2.0)


def test_the_expert_plans_as_the_learner_does_unless_stated() -> None:
    assert make_learner(EXPLAINS, settings()).assumptions.expert.horizon == 8
    stated = {**EXPLAINS, "expert_horizon": 3}
    assert make_learner(stated, settings()).assumptions.expert.horizon == 3


def test_the_experts_cue_is_as_accurate_as_it_takes_it_to_be_unless_stated() -> None:
    full = make_learner(EXPLAINS, settings())
    expert = forager_model(full.model.layout, RED, full.assumptions.expert)
    np.testing.assert_array_equal(full.assumptions.A_expert_cue, expert.A[CUE][:6, :, FIRST])
    mind = make_learner({**EXPLAINS, "actual_accuracy": 0.4}, settings())
    np.testing.assert_allclose(mind.assumptions.A_expert_cue, np.where(np.eye(6), 0.4, 0.12))
    assert mind.assumptions.expert == full.assumptions.expert


def test_what_a_learner_watches_is_chosen_or_random() -> None:
    for watches in ("chosen", "random"):
        make_learner({**EXPLAINS, "watches": watches}, settings())
    with pytest.raises(ValueError, match="watches"):
        make_learner({**EXPLAINS, "watches": "all"}, settings())
    with pytest.raises(ValueError, match="unknown settings"):
        make_learner({"name": "x", "kind": "alone", "watches": "chosen"}, settings())
