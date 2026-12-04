"""Sophisticated-inference planners against independent plain-Python recursions, and the softmax comparator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from social_learning.envs.foraging import MAPS, graph, local_label
from social_learning.models.world import (
    HYPOTHESES,
    ExpertBelief,
    WorldBelief,
    advance_expert,
    initialize_belief,
    initialize_expert,
)
from social_learning.planning.si import expert_destination, expert_law, expert_values, plan_learner
from tests.references import foraging as reference

EXPERT_CASES = [
    ((2, 2, 2), 1, (1 / 6,) * 6, "red", 1),
    ((2, 2, 2), 1, (1 / 6,) * 6, "blue", 2),
    ((2, 2, 2), 0, initialize_expert(("red", "blue", "empty")).map_mass, "red", 3),
    ((2, 2, 2), 0, (0, 0, 0, 0, 0, 1), "blue", 4),
    ((3, 3, 3), 0, initialize_expert(("blue", "red", "empty")).map_mass, "red", 4),
    ((3, 3, 3), 3, initialize_expert(("blue", "red", "empty")).map_mass, "blue", 6),
    ((1, 2, 3), 0, (1 / 6,) * 6, "blue", 3),
]


@pytest.mark.parametrize("precision", [None, 1.0, 4.0])
@pytest.mark.parametrize("arms,position,mass,preference,horizon", EXPERT_CASES)
def test_expert_matches_reference(arms, position, mass, preference, horizon, precision):
    expected = reference.expert(arms, position, mass, preference, horizon, precision)
    state = ExpertBelief(position, tuple(mass))
    values = expert_values(
        graph(arms), state, preference=preference, horizon=horizon, precision=precision
    )
    assert values == pytest.approx(expected, abs=1e-12)


def test_expert_ties_go_to_the_lowest_node():
    g = graph((2, 2, 2))
    state = ExpertBelief(0, (1 / 6,) * 6)  # every arm looks the same
    values = expert_values(g, state, preference="red", horizon=3)
    assert values[1] == pytest.approx(values[3]) == pytest.approx(values[5])
    assert expert_destination(g, state, "red", 3) == 1


def test_expert_recovers_from_a_wrong_patch():
    """H = 6: an expert that finds blue at its believed red patch walks to the other arm."""
    g = graph((3, 3, 3))
    law = expert_law(g, 6)
    map_ = ("blue", "empty", "red")
    state = initialize_expert(("red", "empty", "blue"))  # confidently wrong
    path = []
    for _ in range(12):
        move = law(state, "red")
        state = advance_expert(g, state, move, local_label(g, map_, move))
        path.append(state.position)
    assert path[2] == 3  # went to the believed red patch
    assert path[-1] == g.patches[2]  # and recovered to the true one


def sparse(maps=(0, 3), preferences=("red", "blue"), cues=("red", "blue", "empty")) -> WorldBelief:
    initial = initialize_belief()
    indices = [HYPOTHESES.index((MAPS[m], p, cues)) for m in maps for p in preferences]
    log_mass = np.full(len(HYPOTHESES), -np.inf)
    log_mass[indices] = -math.log(len(indices))
    return WorldBelief(log_mass, initial.expert_beliefs)


def forecast(g, belief, law, steps):
    positions, states = {}, {}
    for i in np.flatnonzero(np.isfinite(belief.log_mass)):
        map_, preference, _ = HYPOTHESES[i]
        state = belief.expert_beliefs[i]
        positions[i], states[i] = [state.position], [state]
        for _ in range(steps):
            move = law(state, preference)
            state = advance_expert(g, state, move, local_label(g, map_, move))
            positions[i].append(state.position)
            states[i].append(state)
    return positions, states


LEARNER_CASES = [
    ((2, 2, 2), 1.0, 1.0, 1.0, 1, 2, 2, 0.0),
    ((2, 2, 2), 1.0, 1.0, 1.0, 1, 2, 2, 0.05),
    ((2, 2, 2), 1.0, 0.0, 0.0, 0, 0, 3, 0.0),
    ((3, 3, 3), 1.0, 1.0, 0.5, 1, 2, 2, 0.01),
    ((2, 2, 2), 1.0, 2.0, 1.0, 1, 1, 3, 0.1),  # the expert leaves after one step
    ((2, 2, 2), 0.0, 1.0, 2.0, 1, 3, 3, 0.02),
]


@pytest.mark.parametrize("target", ["joint", "preference"])
@pytest.mark.parametrize("precision", [None, 1.0])
@pytest.mark.parametrize("arms,reward,alpha,beta,radius,steps,horizon,noise", LEARNER_CASES)
def test_learner_matches_reference(
    arms, reward, alpha, beta, radius, steps, horizon, noise, precision, target
):
    g = graph(arms)
    belief = sparse()
    law = expert_law(g, 3)
    decision = plan_learner(
        g,
        belief,
        horizon=horizon,
        expert_law=law,
        tie_rng=np.random.default_rng(0),
        alpha=alpha,
        beta=beta,
        reward=reward,
        radius=radius,
        expert_steps=steps,
        noise=noise,
        target=target,
        precision=precision,
    )
    positions, states = forecast(g, belief, law, horizon)
    mass = {int(i): float(np.exp(belief.log_mass[i])) for i in positions}
    expected = reference.learner(
        arms,
        mass,
        positions,
        states,
        0,
        horizon=horizon,
        alpha=alpha,
        beta=beta,
        reward=reward,
        radius=radius,
        present_steps=steps,
        noise=noise,
        precision=precision,
        target=target,
    )
    assert decision.action_value == pytest.approx(expected, abs=1e-10)


def test_joint_information_splits_into_preference_and_state():
    g = graph((2, 2, 2))
    belief = initialize_belief()
    decision = plan_learner(
        g,
        belief,
        horizon=1,
        expert_law=expert_law(g, 3),
        tie_rng=np.random.default_rng(0),
        expert_steps=1,
        noise=0.01,
    )
    legal = np.isfinite(decision.action_value)
    parts = decision.preference_information + decision.expert_state_information
    assert decision.expert_information[legal] == pytest.approx(parts[legal], abs=1e-12)
    assert np.all(decision.expert_state_information[legal] >= -1e-12)


def test_known_map_unknown_expert_values_only_expert_information():
    g = graph((2, 2, 2))
    belief = sparse(maps=(0,))
    common = dict(
        horizon=1,
        expert_law=expert_law(g, 3),
        tie_rng=np.random.default_rng(0),
        radius=1,
        expert_steps=1,
    )
    decision = plan_learner(g, belief, alpha=1.0, beta=1.0, **common)
    assert np.nanmax(decision.world_information) == pytest.approx(0, abs=1e-12)
    assert np.nanmax(decision.expert_information) > 0


def test_full_knowledge_learner_reaches_red_within_the_budget():
    """Map known, expert absent: from every start the best-action planner eats red within 9 steps.

    Delay costs nothing inside the horizon, so staying can tie with moving; any tie draw must
    still arrive (the receding horizon makes waiting costly once the budget binds).
    """
    g = graph((3, 3, 3))
    belief = sparse(maps=(5,), preferences=("red",))  # map 5: red at the first patch
    target = g.patches[MAPS[5].index("red")]
    law = expert_law(g, 3)
    for start in range(g.nodes):
        if start == target:
            continue
        for seed in range(5):
            rng, position = np.random.default_rng(seed), start
            for remaining in range(9, 0, -1):
                here = WorldBelief(
                    belief.log_mass, belief.expert_beliefs, learner_position=position
                )
                position = plan_learner(
                    g, here, horizon=min(6, remaining), expert_law=law, tie_rng=rng
                ).destination
                if position == target:
                    break
            assert position == target


def test_random_ties_come_from_the_tie_stream():
    g = graph((2, 2, 2))
    uniform = initialize_belief()
    common = dict(
        horizon=1, expert_law=expert_law(g, 2), alpha=0.0, beta=0.0, reward=0.0, move_cost=0.0
    )
    picks = {
        plan_learner(g, uniform, tie_rng=np.random.default_rng(seed), **common).destination
        for seed in range(30)
    }
    assert len(picks) > 1
    first = [
        plan_learner(g, uniform, tie_rng=np.random.default_rng(7), **common).destination
        for _ in range(2)
    ]
    assert first[0] == first[1]


def test_shorter_rows_equal_separate_searches_and_ties_prefer_sooner():
    from social_learning.planning.search import Expansion, action_values, lexicographic_best

    def expand(node, children):  # a line 0-1-2; reward 1 on arriving at 2, then the episode ends
        if node == 2:
            return []
        moves = [node, node + 1] + ([node - 1] if node > 0 else [])
        return [
            Expansion(m, float(m == 2), [(1.0, m)] if children and m != 2 else []) for m in moves
        ]

    table = action_values(0, 4, 3, expand, key=lambda n: n, shorter=True)
    for row, horizon in enumerate(range(4, 0, -1)):
        assert table[row] == pytest.approx(action_values(0, horizon, 3, expand, key=lambda n: n))
    assert table[0][0] == table[0][1] == 1.0  # waiting a step ties with moving at horizon 4
    assert list(lexicographic_best(table, 1e-6)) == [1]  # the same value, sooner
