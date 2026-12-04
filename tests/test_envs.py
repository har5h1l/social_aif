import numpy as np
import pytest

from social_learning.envs.foraging import (
    ABSENT,
    OUT_OF_VIEW,
    ForagingWorld,
    cue_probability,
    draw_cues,
    graph,
    local_label,
    social_observation,
)


def test_three_arm_graph_is_the_original_graph():
    g = graph((2, 2, 2))
    assert g.edges == ((0, 1), (1, 2), (0, 3), (3, 4), (0, 5), (5, 6))
    assert g.patches == (2, 4, 6)
    assert g.distance(2, 6) == 4 and g.toward(0, 4) == 3


def test_arbitrary_arms_and_corridors():
    g = graph((3, 1, 2))
    assert g.nodes == 7 and g.patches == (3, 4, 6)
    assert g.node_at(2, 2) == 6 and g.depth(6) == 2 and g.arm_of(4) == 1
    assert g.distance(3, 6) == 5
    with pytest.raises(ValueError):
        g.move(0, 2)


def test_slips_use_each_agents_stream_and_eating_ends_the_episode():
    g = graph((2, 2))
    world = ForagingWorld(
        g,
        {2: "red"},
        ("red",),
        ("red",),
        np.random.default_rng(0),
        np.random.default_rng(1),
        learner_rho=0.0,
    )
    assert world.step_learner(1) == 0 and world.learner_moves == 1
    sure = ForagingWorld(
        g, {2: "red"}, ("red",), (), np.random.default_rng(0), np.random.default_rng(1)
    )
    sure.step_learner(1)
    sure.step_learner(2)
    assert sure.learner_ate == "red"
    with pytest.raises(ValueError):
        sure.step_learner(2)


def test_observations_and_cues():
    g = graph((2, 2, 2))
    assert local_label(g, ("blue", "red", "empty"), 4) == "red"
    assert local_label(g, ("blue", "red", "empty"), 1) == "NO_PATCH"
    assert social_observation(g, 0, 1, radius=1, expert_present=True) == 1
    assert social_observation(g, 0, 2, radius=1, expert_present=True) == OUT_OF_VIEW
    assert social_observation(g, 0, 1, radius=1, expert_present=False) == ABSENT
    assert sum(
        cue_probability(("red", "blue", "empty"), c)
        for c in __import__("itertools").product(("red", "blue", "empty"), repeat=3)
    ) == pytest.approx(1)
    assert cue_probability(("red", "blue", "empty"), ("red", "blue", "empty")) == pytest.approx(
        0.8**3
    )
    assert draw_cues(("red", "blue", "empty"), np.random.default_rng(3)) in __import__(
        "itertools"
    ).product(("red", "blue", "empty"), repeat=3)


def test_social_channel_keeps_with_one_minus_noise_and_spreads_the_rest_uniformly():
    from social_learning.envs.foraging import ABSENT, OUT_OF_VIEW, social_channel

    g = graph((2, 2, 2))
    rng = np.random.default_rng(0)
    draws = [social_channel(3, g, 0.2, rng) for _ in range(40_000)]
    alphabet = [*range(g.nodes), OUT_OF_VIEW]
    frequency = {s: draws.count(s) / len(draws) for s in alphabet}
    assert frequency[3] == pytest.approx(0.8, abs=0.01)
    for s in alphabet:
        if s != 3:
            assert frequency[s] == pytest.approx(0.2 / (len(alphabet) - 1), abs=0.005)
    assert all(social_channel(ABSENT, g, 0.9, rng) == ABSENT for _ in range(100))
