import math

import numpy as np
import pytest

from social_learning.envs.foraging import (
    ABSENT,
    MAPS,
    cue_probability,
    draw_cues,
    draw_map,
    graph,
    local_label,
)
from social_learning.inference import ImpossibleEvidence
from social_learning.models.world import (
    HYPOTHESES,
    Observation,
    accuracy_given_preference,
    accuracy_marginal,
    advance_expert,
    condition_observation,
    condition_own_cues,
    expert_red_probability,
    hypotheses,
    initialize_belief,
    initialize_expert,
    map_marginal,
    mass_on_expert_belief,
)
from social_learning.planning.si import expert_destination, expert_law

G = graph((2, 2, 2))


def step_to_node_one(state, preference):
    return 1 if state.position == 0 else state.position


def run(p_red, observations, noise=0.0):
    belief = initialize_belief(p_red=p_red)
    for position, observation in observations:
        belief = condition_observation(
            G,
            belief,
            observation,
            learner_position=position,
            expert_law=step_to_node_one,
            radius=1,
            expert_present=True,
            social_noise=noise,
        ).belief
    return belief


def test_initial_belief_is_normalized_and_matches_the_cue_law():
    belief = initialize_belief(p_red=0.3)
    assert np.exp(belief.log_mass).sum() == pytest.approx(1)
    assert expert_red_probability(belief) == pytest.approx(0.3)
    assert map_marginal(belief) == pytest.approx(np.full(6, 1 / 6))


def test_preference_equal_is_the_red_preference_slice_of_the_joint_posterior():
    observations = [(1, Observation("NO_PATCH", 1)), (2, Observation("blue", 1))]
    joint = run(0.5, observations)
    equal = run(1.0, observations)
    red = np.array([p == "red" for _, p, _ in HYPOTHESES])
    sliced = np.where(red, joint.log_mass, -np.inf)
    sliced -= np.log(np.exp(sliced).sum())
    assert np.exp(equal.log_mass) == pytest.approx(np.exp(sliced), abs=1e-12)


def test_impossible_expert_move_raises_without_noise_and_is_scored_with_noise():
    impossible = [(0, Observation("NO_PATCH", 3))]  # the modeled expert always goes to node 1
    with pytest.raises(ImpossibleEvidence):
        run(0.5, impossible)
    belief = initialize_belief()
    update = condition_observation(
        G,
        belief,
        impossible[0][1],
        learner_position=0,
        expert_law=step_to_node_one,
        radius=1,
        expert_present=True,
        social_noise=0.01,
    )
    assert update.social_log_evidence == pytest.approx(math.log(0.01 / 7))
    assert np.exp(update.belief.log_mass) == pytest.approx(np.exp(belief.log_mass))


def test_absent_expert_contributes_no_evidence_and_is_not_simulated():
    def forbidden(state, preference):
        raise AssertionError("an absent expert must not be simulated")

    update = condition_observation(
        G,
        initialize_belief(),
        Observation("NO_PATCH", ABSENT),
        learner_position=1,
        expert_law=forbidden,
        radius=1,
        expert_present=False,
        social_noise=0.05,
    )
    assert update.log_evidence == pytest.approx(0) and update.social_log_evidence == 0


def test_patch_observation_is_exact():
    belief = run(0.5, [(1, Observation("NO_PATCH", 1)), (2, Observation("red", 1))])
    assert map_marginal(belief)[[i for i, m in enumerate(MAPS) if m[0] != "red"]].sum() == 0


def test_true_belief_experts_know_their_map_and_cues_carry_nothing():
    belief = initialize_belief(p_red=0.4, expert_knows_map=True)
    assert np.exp(belief.log_mass).sum() == pytest.approx(1)
    assert expert_red_probability(belief) == pytest.approx(0.4)
    for (map_, _, _), state in zip(HYPOTHESES, belief.expert_beliefs):
        assert state.map_mass == tuple(float(m == map_) for m in MAPS)
    cue_marginal = np.exp(belief.log_mass).reshape(6, 2, 27).sum(axis=(0, 1))
    assert cue_marginal == pytest.approx(np.full(27, 1 / 27))


@pytest.mark.parametrize("preference, red_side", [("blue", False), ("red", True)])
def test_following_the_expert_identifies_its_preference_known_answer(preference, red_side):
    """Known answer: a learner trailing one step behind the expert (so it sees the patch the
    expert stops at) moves P(expert prefers red) to the truth within 6 episodes. From the hub
    alone it cannot: a red-seeker at a red patch and a blue-seeker at a blue patch look alike."""
    law = expert_law(G, 2)
    rng = np.random.default_rng(7)
    p_red = 0.5
    for _ in range(6):
        map_ = draw_map(rng)
        expert = initialize_expert(draw_cues(map_, rng, 0.8), 0.8)
        belief, learner = initialize_belief(p_red=p_red), 0
        for _ in range(4):
            move = expert_destination(G, expert, preference, 2)
            expert = advance_expert(G, expert, move, local_label(G, map_, move))
            belief = condition_observation(
                G,
                belief,
                Observation(local_label(G, map_, learner), expert.position),
                learner_position=learner,
                expert_law=law,
                radius=10,
                expert_present=True,
                social_noise=0.01,
            ).belief
            learner = G.toward(learner, expert.position)
        p_red = expert_red_probability(belief)
    assert (p_red > 0.95) if red_side else (p_red < 0.05)


def test_one_cue_accuracy_gives_exactly_the_base_hypothesis_space():
    base = initialize_belief(p_red=0.3)
    one = initialize_belief(p_red=0.3, accuracies=(0.8,))
    assert np.array_equal(base.log_mass, one.log_mass)
    assert base.expert_beliefs == one.expert_beliefs
    assert [h[:3] for h in hypotheses((0.8,))] == list(HYPOTHESES)


def test_inferred_cue_accuracy_prior_matches_a_reference_joint():
    accuracies = (0.6, 0.8, 0.95)
    table = np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]])  # P(accuracy | red), P(accuracy | blue)
    belief = initialize_belief(p_red=0.3, accuracies=accuracies, accuracy_given_preference=table)
    for (map_, preference, cues, accuracy), log_mass, state in zip(
        hypotheses(accuracies), belief.log_mass, belief.expert_beliefs
    ):
        p_preference = 0.3 if preference == "red" else 0.7
        weight = table[0 if preference == "red" else 1, accuracies.index(accuracy)]
        expected = cue_probability(map_, cues, accuracy) * p_preference * weight / len(MAPS)
        assert math.exp(log_mass) == pytest.approx(expected, rel=1e-12)
        assert state == initialize_expert(cues, accuracy)
    assert accuracy_given_preference(belief, table) == pytest.approx(table)
    assert accuracy_marginal(belief) == pytest.approx(0.3 * table[0] + 0.7 * table[1])
    with pytest.raises(ValueError):
        initialize_belief(accuracies=accuracies, expert_knows_map=True)


def test_own_cues_change_only_the_map_factor_by_bayes_rule():
    cues = ("red", "empty", "red")
    prior = initialize_belief(p_red=0.3)
    belief = condition_own_cues(prior, cues, 0.95)
    likelihood = np.array([cue_probability(m, cues, 0.95) for m in MAPS])
    expected = map_marginal(prior) * likelihood
    assert map_marginal(belief) == pytest.approx(expected / expected.sum(), abs=1e-12)
    assert expert_red_probability(belief) == pytest.approx(0.3)
    assert belief.expert_beliefs == prior.expert_beliefs


def test_mass_on_expert_belief_counts_hypotheses_holding_that_belief():
    belief = initialize_belief(p_red=0.5)
    state = initialize_expert(("red", "blue", "empty"))
    mass = sum(
        math.exp(m) for (_, _, cues), m in zip(HYPOTHESES, belief.log_mass)
        if initialize_expert(cues) == state
    )  # fmt: skip
    assert mass_on_expert_belief(belief, state.map_mass) == pytest.approx(mass)
    assert 0 < mass < 1
