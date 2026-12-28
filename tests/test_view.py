"""A limited view of the expert: what is seen, what the learner infers from not seeing, and plans
whose information about the expert depends on where the learner goes."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from social_learning import loop
from social_learning.analysis.variants import same_choices, summary
from social_learning.configs import load_config
from social_learning.env import (
    CELLS,
    DOWN,
    EAT,
    LEFT,
    MANHATTAN,
    MAPS,
    NO_CUE,
    NO_PATCH,
    RED,
    RIGHT,
    START,
    STAY,
    UP,
    WATCH,
    ForagingEnv,
    Observation,
    View,
    allowed,
    destination,
    layouts,
)
from social_learning.expert_model import (
    CONTENTS,
    EXPERT_START,
    A_expert,
    A_expert_states,
    imagined_moves,
    imagined_paths,
)
from social_learning.learners import make_learner as make_from_config
from social_learning.maths import softmax
from social_learning.model import Traits, forager_model
from social_learning.planning import plan, plan_in_view
from social_learning.runs import load
from tests.episodes import draw_world, make_learner, some_layouts

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NEAR, WATCHING, NEAR_WATCH = View("near", 2), View("watch"), View("near_watch", 2)
CORNER = 0  # the cell in the top left corner, 4 steps from the start


def learner_with(view: View, layout, **settings):
    return replace(make_learner(layout, **settings), view=view)


def start(learner, layout, contents=0):
    env = ForagingEnv(layout, contents, wants=RED, cue=NO_CUE, steps=9)
    return learner.infer_states(env.reset(), learner.prior())


def with_horizon(learner, horizon):
    traits = replace(learner.model.traits, horizon=horizon)
    return replace(learner, model=forager_model(learner.model.layout, RED, traits))


def expert_at(belief, cell):
    """The same belief, with the expert certainly in ``cell`` and hungry, under every hypothesis."""
    states = np.zeros_like(belief.expert_states)
    states[:, cell, 0, 0] = np.exp(belief.log_q)
    return replace(belief, expert_states=states)


# ---- The environment ----


def test_the_default_view_sees_every_move_and_no_cell():
    layout = layouts()[0]
    env = ForagingEnv(layout, 0, wants=RED, cue=NO_CUE, steps=9)
    env.reset()
    seen = env.step(UP, DOWN)
    assert seen.expert_action == DOWN and seen.expert_cell is None


def test_out_of_view_moves_are_not_seen():
    layout = layouts()[0]
    env = ForagingEnv(layout, 0, wants=RED, cue=NO_CUE, steps=9, view=NEAR)
    env.reset()
    expert, learner = START, START
    for own, move in ((UP, DOWN), (UP, DOWN), (STAY, STAY), (DOWN, STAY)):
        seen = env.step(own, move)
        expert, learner = destination(expert, move), destination(learner, own)
        near = MANHATTAN[learner, expert] <= 2
        assert (seen.expert_action is not None) == near
        assert seen.expert_cell == (expert if near else None)
        assert seen.expert_action in ((move,) if near else (None,))


def test_only_watching_shows_the_expert():
    layout = layouts()[0]
    env = ForagingEnv(layout, 0, wants=RED, cue=NO_CUE, steps=9, view=WATCHING)
    env.reset()
    assert env.step(UP, UP).expert_action is None
    seen = env.step(WATCH, LEFT)
    assert seen.expert_action == LEFT and seen.cell == destination(START, UP)
    assert seen.expert_cell == destination(destination(START, UP), LEFT)
    assert env.taken == 2


def test_watching_is_only_an_action_of_the_watch_view():
    layout = layouts()[0]
    for view in (View(), NEAR):
        env = ForagingEnv(layout, 0, wants=RED, cue=NO_CUE, steps=9, view=view)
        env.reset()
        with pytest.raises(ValueError):
            env.step(WATCH, STAY)
    with pytest.raises(ValueError):
        View("sideways")


# ---- Inference ----


def test_an_unseen_move_while_not_watching_says_nothing_about_the_expert():
    layout = some_layouts(1, 31)[0]
    learner = learner_with(WATCHING, layout)
    belief = start(learner, layout)
    after = learner.infer_states(Observation(START, NO_PATCH, 8), belief)
    np.testing.assert_allclose(after.log_q, belief.log_q, atol=1e-12, rtol=0)
    assert after.expert_score == 0.0
    # but the expert moved: it is no longer surely at the start
    where = after.expert_states.sum(axis=(0, 2, 3))
    assert where[START] < 1 and (where > 0).sum() > 1


def test_not_seeing_the_expert_nearby_is_evidence_that_it_is_away():
    layout = some_layouts(1, 32)[0]
    learner = learner_with(NEAR, layout)
    belief = expert_at(start(learner, layout), CORNER)
    belief = replace(belief, steps_left=9)
    after = learner.infer_states(Observation(START, NO_PATCH, 8), belief)
    # P(unseen | h) = sum of the actions that end out of view
    likelihood = A_expert(
        layout, learner.assumptions.expert, 0.01, replace(EXPERT_START, cell=CORNER), 9
    )
    away = np.array([MANHATTAN[START, destination(CORNER, a)] > 2 for a in range(6)])
    expected = np.exp(belief.log_q) * (likelihood * away[:, None]).sum(axis=0)
    np.testing.assert_allclose(np.exp(after.log_q), expected / expected.sum(), atol=1e-12)
    assert after.expert_score == pytest.approx(math.log(expected.sum()), abs=1e-12)


@pytest.mark.parametrize("seed", [33, 34])
def test_a_learner_that_watches_every_step_infers_as_the_default_learner(seed):
    rng = np.random.default_rng(seed)
    layout = some_layouts(1, seed)[0]
    world = draw_world(rng)
    usual, watcher = make_learner(layout), learner_with(WATCHING, layout)
    moves = imagined_moves(layout, usual.assumptions.expert, EXPERT_START, 9)
    walk = moves[world[2] * 36 + world[0] * 6 + world[1]]
    envs = [
        ForagingEnv(layout, world[0], wants=RED, cue=NO_CUE, steps=9, view=view)
        for view in (View(), WATCHING)
    ]
    beliefs = [
        agent.infer_states(env.reset(), agent.prior()) for agent, env in zip((usual, watcher), envs)
    ]
    for move in walk:
        np.testing.assert_allclose(
            usual.A_expert(beliefs[0]), watcher.A_expert(beliefs[1]), atol=1e-12, rtol=0
        )
        seen = envs[0].step(STAY, int(move)), envs[1].step(WATCH, int(move))
        beliefs = [agent.infer_states(o, b) for agent, o, b in zip((usual, watcher), seen, beliefs)]
        np.testing.assert_allclose(beliefs[0].log_q, beliefs[1].log_q, atol=1e-9, rtol=0)
        assert beliefs[0].expert_score == pytest.approx(beliefs[1].expert_score, abs=1e-9)
        assert beliefs[1].expert_cell == beliefs[0].expert_cell


def test_the_averaged_policy_is_a_distribution():
    layout = some_layouts(1, 35)[0]
    learner = learner_with(WATCHING, layout)
    belief = start(learner, layout)
    for _ in range(3):
        belief = learner.infer_states(Observation(START, NO_PATCH, belief.steps_left - 1), belief)
    rows = A_expert_states(
        layout, learner.assumptions.expert, 0.01, belief.expert_states, belief.steps_left
    )
    np.testing.assert_allclose(rows.sum(axis=0), 1.0, atol=1e-12)


# ---- Planning ----


def reference_q(model, view, cell, particles, depth, curious):
    """Q by listing every observation, with the information written as entropies.

    particles: (probability, map, moves, cells) of each hypothesis and expert state.
    """
    layout, gamma = model.layout, model.traits.gamma
    step, meal = model.traits.step, model.traits.food + model.traits.step

    def entropy(probabilities):
        return -sum(p * math.log(p) for p in probabilities if p > 0)

    def q(t, cell, belief):
        total = sum(p for p, *_ in belief)
        belief = [(p / total, *rest) for p, *rest in belief]
        possible = list(np.flatnonzero(allowed(layout, cell))) + [WATCH] * view.watches
        values = np.full(6 + view.watches, -np.inf)
        for action in possible:
            here = layout.index(cell) if cell in layout else None
            if action == EAT and here is not None:
                if all(MAPS[x, here] == RED for _, x, *_ in belief):
                    values[action] = meal
                    continue
            after = cell if action == WATCH else destination(cell, action)
            outcomes: dict = {}
            for p, x, moves, cells in belief:
                watched = action == WATCH or not view.watches
                near = MANHATTAN[after, cells[t]] <= 2 or not view.by_distance
                sees = watched and near
                patch = MAPS[x, layout.index(after)] if after in layout else None
                key = (patch, (moves[t], cells[t]) if sees else None)
                outcomes.setdefault(key, []).append((p, x, moves, cells))
            chances = [sum(p for p, *_ in group) for group in outcomes.values()]
            information = entropy(chances)
            if not curious:  # take out H(o | x)
                for x in range(6):
                    px = sum(p for p, y, *_ in belief if y == x)
                    if px > 0:
                        given = [sum(p for p, y, *_ in g if y == x) / px for g in outcomes.values()]
                        information -= px * entropy(given)
            later = 0.0
            if t + 1 < depth:
                for chance, group in zip(chances, outcomes.values()):
                    after_q = q(t + 1, after, group)
                    later += chance * float(
                        (softmax(after_q, gamma) * np.where(np.isfinite(after_q), after_q, 0)).sum()
                    )
            values[action] = step + information + later
        return values

    return q(0, cell, particles)


def planner_inputs(learner, belief, ahead):
    held = belief.expert_states > 0
    hypothesis, moves, cells = imagined_paths(
        learner.model.layout, learner.assumptions.expert, held, belief.steps_left
    )
    return belief.expert_states[held], CONTENTS[hypothesis], moves[:, :ahead], cells[:, :ahead]


@pytest.mark.parametrize(
    "view", [View(), NEAR, WATCHING, NEAR_WATCH], ids=["all", "near", "watch", "near_watch"]
)
@pytest.mark.parametrize("curious", [True, False])
def test_the_planner_against_listing_every_observation(view, curious):
    layout = some_layouts(1, 36)[0]
    learner = learner_with(WATCHING, layout)  # a spread belief about where the expert is
    belief = start(learner, layout)
    for _ in range(2):
        belief = learner.infer_states(Observation(START, NO_PATCH, belief.steps_left - 1), belief)
    weights, maps, moves, cells = planner_inputs(learner, belief, 3)
    found = plan_in_view(learner.model, START, weights, maps, moves, cells, view, curious)
    particles = [(w, int(x), tuple(m), tuple(c)) for w, x, m, c in zip(weights, maps, moves, cells)]
    expected = reference_q(learner.model, view, START, particles, 3, curious)
    np.testing.assert_allclose(found, expected, atol=1e-9, rtol=0)


@pytest.mark.parametrize("ahead", [1, 4, 9])
def test_with_every_move_seen_the_planner_is_the_usual_one(ahead):
    for layout in some_layouts(3, 37):
        learner = make_learner(layout)
        belief = start(learner, layout, contents=2)
        held = belief.log_q > -np.inf
        moves = imagined_moves(layout, learner.assumptions.expert, belief.expert_state, 9)
        usual = plan(
            learner.model,
            START,
            np.exp(belief.log_q[held]),
            CONTENTS[held],
            moves[held, :ahead],
            True,
        )
        states = np.zeros((72, CELLS, 8, 2))
        states[:, START, 0, 0] = np.exp(belief.log_q)
        weights, maps, paths, cells = planner_inputs(
            learner, replace(belief, expert_states=states), ahead
        )
        found = plan_in_view(learner.model, START, weights, maps, paths, cells, View(), True)
        np.testing.assert_allclose(found, usual, atol=1e-12, rtol=0)


def social_term(learner, belief):
    """Q with social curiosity minus Q without it, for each possible action."""
    curious, without = (
        replace(learner, social_curiosity=on).infer_policies(belief)[1] for on in (True, False)
    )
    finite = np.isfinite(curious)
    return np.where(finite, curious - np.where(finite, without, 0.0), np.nan)


def undecided(view: View, seed: int = 38, horizon: int = 1):
    """A learner ``horizon`` steps ahead, and a belief whose hypotheses imagine different next moves.

    The learner stands at the start and sees the expert's moves until they no longer agree.
    """
    rng = np.random.default_rng(seed)
    layout = some_layouts(1, seed)[0]
    world = draw_world(rng)
    usual = make_learner(layout)
    walk = imagined_moves(layout, usual.assumptions.expert, EXPERT_START, 9)
    watcher = learner_with(WATCHING, layout)
    env = ForagingEnv(layout, world[0], wants=RED, cue=NO_CUE, steps=9, view=WATCHING)
    belief = watcher.infer_states(env.reset(), watcher.prior())
    for move in walk[world[2] * 36 + world[0] * 6 + world[1]]:
        _, moves, _ = imagined_paths(
            layout, watcher.assumptions.expert, belief.expert_states > 0, belief.steps_left
        )
        if len(set(moves[:, 0])) > 1:
            break
        belief = watcher.infer_states(env.step(WATCH, int(move)), belief)
    else:
        raise AssertionError("the hypotheses never disagree")
    if view.limited:
        return with_horizon(replace(watcher, view=view), horizon), belief
    plain = replace(belief, expert_state=_certain(belief), expert_states=None)
    return with_horizon(usual, 1), plain


def _certain(belief):
    states = belief.expert_states.sum(axis=0)
    cell, visited, fed = (int(i[0]) for i in np.nonzero(states > 1e-9))
    fed_by_hypothesis = belief.expert_states[:, cell, visited, 1] > 0
    return replace(EXPERT_START, cell=cell, visited=visited, fed=fed_by_hypothesis)


def test_seeing_every_move_the_social_term_is_the_same_for_every_move():
    """The problem: with the usual view, one step ahead, the social term cannot steer."""
    learner, belief = undecided(View())
    social = social_term(learner, belief)
    moves = social[:EAT][np.isfinite(social[:EAT])]
    assert moves.min() > 1e-3 and moves.max() - moves.min() < 1e-12


def test_with_a_limited_view_the_social_term_rewards_going_near_the_expert():
    learner, belief = undecided(NEAR)
    expert = belief.expert_cell
    # put the learner 3 steps from the expert, where one move leads 4 steps away
    for cell in np.flatnonzero(MANHATTAN[expert] == 3):
        away = [
            a
            for a in range(EAT)
            if allowed(learner.model.layout, cell)[a]
            and MANHATTAN[expert, destination(cell, a)] == 4
        ]
        if away:
            break
    social = social_term(learner, replace(belief, cell=int(cell)))
    assert social[away[0]] == pytest.approx(0.0, abs=1e-12)
    assert np.nanmax(social[:EAT]) > 1e-3


def test_with_a_watch_action_the_social_term_rewards_watching():
    learner, belief = undecided(WATCHING)
    social = social_term(learner, belief)
    assert social[WATCH] > 1e-3
    np.testing.assert_allclose(social[:EAT][np.isfinite(social[:EAT])], 0.0, atol=1e-12)
    # and it changes the choice: watching becomes more probable with social curiosity
    curious, _ = learner.infer_policies(belief)
    without, _ = replace(learner, social_curiosity=False).infer_policies(belief)
    assert curious[WATCH] > without[WATCH]


def test_without_look_ahead_watching_is_worth_staying():
    layout = some_layouts(1, 39)[0]
    learner = learner_with(WATCHING, layout, foresee=False)
    _, values = learner.infer_policies(start(learner, layout))
    assert len(values) == 7 and values[WATCH] == values[STAY]


# ---- Watching within the view radius (near_watch) ----


def test_watching_shows_the_expert_only_within_the_radius():
    layout = layouts()[0]
    env = ForagingEnv(layout, 0, wants=RED, cue=NO_CUE, steps=9, view=NEAR_WATCH)
    env.reset()
    seen = env.step(WATCH, UP)  # the expert is 1 step away
    assert seen.expert_action == UP and seen.expert_cell == destination(START, UP)
    assert env.step(DOWN, STAY).expert_action is None  # near, but not watching
    env.step(WATCH, UP)  # the expert is 2 up, the learner 1 down: 3 apart
    far = env.step(WATCH, STAY)
    assert MANHATTAN[env.cell, env.expert_cell] > 2
    assert far.expert_action is None and far.expert_cell is None


def test_watching_without_seeing_is_evidence_and_not_watching_is_not():
    layout = some_layouts(1, 32)[0]
    learner = learner_with(NEAR_WATCH, layout)
    belief = expert_at(start(learner, layout), 1)  # 3 steps away: it may step into view
    unseen = Observation(START, NO_PATCH, 8)
    walked = learner.infer_states(unseen, learner.update_empirical_prior(STAY, belief))
    np.testing.assert_allclose(walked.log_q, belief.log_q, atol=1e-12, rtol=0)
    assert walked.expert_score == 0.0
    looked = learner.infer_states(unseen, learner.update_empirical_prior(WATCH, belief))
    near = replace(learner, view=NEAR).infer_states(unseen, belief)
    np.testing.assert_allclose(looked.log_q, near.log_q, atol=1e-12, rtol=0)
    assert looked.expert_score == pytest.approx(near.expert_score, abs=1e-12)
    assert looked.expert_score < 0


def test_with_watching_near_the_social_term_rewards_only_watching():
    learner, belief = undecided(NEAR_WATCH)
    social = social_term(learner, belief)
    assert social[WATCH] > 1e-3
    np.testing.assert_allclose(social[:EAT][np.isfinite(social[:EAT])], 0.0, atol=1e-12)
    curious, _ = learner.infer_policies(belief)
    without, _ = replace(learner, social_curiosity=False).infer_policies(belief)
    assert curious[WATCH] > without[WATCH]


def test_going_near_before_watching_has_social_value():
    learner, belief = undecided(NEAR_WATCH)
    expert = belief.expert_cell
    far = [c for c in np.flatnonzero(MANHATTAN[expert] == 4) if c not in learner.model.layout]
    cell = int(far[0])
    there = replace(belief, cell=cell)
    # one step ahead, watching from here shows nothing, so it is worth nothing socially
    assert social_term(learner, there)[WATCH] == pytest.approx(0.0, abs=1e-12)
    # three steps ahead, a move towards the expert is: it makes a later watch informative
    social = social_term(with_horizon(learner, 3), there)
    possible = [a for a in range(EAT) if allowed(learner.model.layout, cell)[a]]
    towards = [a for a in possible if MANHATTAN[expert, destination(cell, a)] < 4]
    away = [a for a in possible if MANHATTAN[expert, destination(cell, a)] >= 4]
    assert max(social[a] for a in towards) > 1e-3
    assert max(social[a] for a in towards) > max(social[a] for a in away)


# ---- Runs ----


@pytest.mark.parametrize("name", ["near", "watch", "near_watch"])
def test_tiny_runs_of_each_variant(name, tmp_path):
    folder = loop.run_config(
        CONFIGS / "tests" / f"tiny_{name}.toml", scale="smoke", output_root=tmp_path
    )
    steps, episodes = load(folder, "steps"), load(folder, "episodes")
    assert set(steps["expert_seen"].dropna()) <= {0, 1}
    assert steps["expert_cell"].notna().all()
    social = steps[steps["agent"] != "solitary"]
    assert 0 < social["expert_seen"].mean() < 1 or name == "near"
    if name == "watch":
        assert (steps["action"] == WATCH).any()
        assert ((steps["action"] == WATCH) == (steps["expert_seen"] == 1)).all()
    if name == "near_watch":
        assert (steps["action"] == WATCH).any()
        assert (steps.loc[steps["expert_seen"] == 1, "action"] == WATCH).all()
        assert (
            MANHATTAN[steps["cell"], steps["expert_cell"]][steps["expert_seen"] == 1] <= 2
        ).all()
    assert set(episodes["agent"]) == {"full", "no_look_ahead", "no_social_curiosity", "solitary"}
    table = summary(folder)
    effect = table[(table["agent"] == "full") & (table["what"] == "minus no_social_curiosity")]
    assert set(effect["measure"]) >= {"survived", "expert_seen", "watches", "distance"}
    assert 0 <= same_choices(folder) <= 1


def test_variant_configs_hold_the_main_learners_and_their_view():
    for name, kind in (("near", "near"), ("watch", "watch"), ("near_watch", "near_watch")):
        settings = load_config(CONFIGS / "variants" / f"{name}.toml", "full")
        assert settings["learner"]["view"] == kind
        assert settings["run"]["seeds"] == 5000
        names = {entry["name"] for entry in settings["agents"]}
        assert {"full", "no_social_curiosity", "true_belief", "solitary", "no_look_ahead"} <= names
        for entry in settings["agents"]:
            make_from_config(entry, settings)


def test_learners_that_need_every_move_refuse_a_limited_view():
    settings = load_config(CONFIGS / "tests" / "tiny_near.toml", "smoke")
    with pytest.raises(ValueError):
        make_from_config({"name": "reaction", "kind": "reads_reactions"}, settings)
    watching = load_config(CONFIGS / "tests" / "tiny_watching.toml", "smoke")
    watching["learner"]["view"] = "near"
    with pytest.raises(ValueError):
        make_from_config(watching["agents"][0], watching)
