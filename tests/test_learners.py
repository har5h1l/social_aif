"""Preference-learning learners: explanation without adoption, the watch rule, the copier."""

import numpy as np
import pytest

from social_learning.learners import PreferenceLearner, PreferenceSettings
from social_learning.models import preferences as pref

OWN = (0.7, 0.1)


def settings(learner_rho=1.0, expert_rho=1.0, resolution=101):
    return PreferenceSettings(
        grid=pref.PreferenceGrid(resolution),
        steps_per_episode=8,
        wait_cost=0.02,
        learner_rho=learner_rho,
        expert_rho=expert_rho,
        expert_gamma=10.0,
        assumed_gamma=10.0,
        observation_noise=0.0,
        learner_preference=OWN,
    )


def start(agent, layout, present=True, seed=0):
    agent.start_episode(layout, present, np.random.default_rng(seed))


def watch_many(agent, truth, s, count=150, seed=3):
    """Feed ``count`` first-move records of an expert acting with the expert's rho."""
    rng = np.random.default_rng(seed)
    layouts = pref.layouts()
    for _ in range(count):
        layout = layouts[rng.integers(len(layouts))]
        start(agent, layout)
        choice = rng.choice(
            3, p=pref.choice_probabilities(np.array(truth), layout, s.expert_rho, 10.0)
        )
        moved = choice < 2 and rng.random() < s.expert_rho
        agent.observe_expert(int(choice) if moved else 2)


def test_equal_dynamics_misattributes_and_given_dynamics_recovers_kappa():
    s = settings(learner_rho=0.6, expert_rho=0.9)
    truth = (0.6, 0.2)
    equal = PreferenceLearner("dynamics_equal", s)
    given = PreferenceLearner("dynamics_given", s)
    for agent in (equal, given):
        watch_many(agent, truth, s)
    assert pref.posterior_mean(equal.log_mass, s.grid)[1] / truth[1] == pytest.approx(
        0.6 / 0.9, abs=0.1
    )
    assert pref.posterior_mean(given.log_mass, s.grid)[1] / truth[1] == pytest.approx(1, abs=0.1)


def test_explaining_is_not_adopting_own_values_stay_on_c_f():
    s = settings(resolution=41)
    agent = PreferenceLearner("dynamics_equal", s)
    layout = pref.Layout(2, 3)
    start(agent, layout)
    before = agent.own_values()
    watch_many(agent, (0.1, 0.4), s, count=40)  # an expert that wants blue and hates walking
    start(agent, layout)
    after = agent.own_values()
    expected = pref.option_utilities(np.array(OWN), layout, 1.0)
    assert after == pytest.approx(before) and after == pytest.approx(expected, abs=1e-6)
    assert pref.posterior_mean(agent.log_mass, s.grid)[0] < 0.4  # but it did learn c_E


def test_watch_rule_is_beta_times_eig_against_the_cost():
    s = settings(resolution=41)
    waits = {True: 0, False: 0}
    for beta in (0.0, 0.05, 1.0):
        for count in (0, 3, 20):
            agent = PreferenceLearner("dynamics_equal", s, beta=beta)
            watch_many(agent, (0.6, 0.2), s, count=count, seed=count)
            for layout in pref.layouts():
                start(agent, layout)
                eig = pref.watch_information(agent.log_mass, s.grid, layout, agent.model)
                if abs(beta * eig - s.wait_cost) < 1e-9:
                    continue
                action, _ = agent.decide(1)
                assert (action == "wait") == (beta * eig > s.wait_cost)
                waits[action == "wait"] += 1
                if beta == 0.0:
                    assert action != "wait"
    assert waits[True] and waits[False]


def test_forced_watching_and_the_copier_always_wait_then_act_on_c_f():
    s = settings(resolution=21)
    layout = pref.Layout(1, 5)
    for agent in (
        PreferenceLearner("dynamics_equal", s, beta=0.0, watch="always"),
        PreferenceLearner("copier", s),
    ):
        start(agent, layout)
        assert agent.decide(1)[0] == "wait"
        agent.observe_expert(1)  # the expert moved toward blue
        own = pref.OPTIONS[int(np.argmax(pref.option_utilities(np.array(OWN), layout, 1.0)))]
        assert agent.decide(2)[0] == own


def test_prior_never_watches_or_updates():
    s = settings(resolution=21)
    agent = PreferenceLearner("prior", s)
    start(agent, pref.Layout(3, 3))
    assert agent.decide(1)[0] != "wait"
    before = agent.log_mass.copy()
    assert agent.observe_expert(0) is None
    assert np.array_equal(before, agent.log_mass)


def test_predictions_are_normalized_and_bayesian_ones_use_the_posterior():
    s = settings(resolution=21)
    agent, copier = PreferenceLearner("dynamics_equal", s), PreferenceLearner("copier", s)
    watch_many(agent, (0.8, 0.1), s, count=5)
    watch_many(copier, (0.8, 0.1), s, count=5)
    layout = pref.Layout(2, 2)
    start(agent, layout)
    start(copier, layout)
    expected = np.exp(agent.log_mass) @ agent.model.likelihood(s.grid, layout)
    assert agent.predict() == pytest.approx(expected)
    assert agent.predict().sum() == pytest.approx(1) and copier.predict().sum() == pytest.approx(1)


@pytest.mark.parametrize("truth", [(0.9, 0.05), (0.1, 0.05), (0.5, 0.45)])
def test_dynamics_equal_reaches_the_true_regime_from_a_matched_expert(truth):
    s = settings(resolution=41)
    agent = PreferenceLearner("dynamics_equal", s)
    watch_many(agent, truth, s, count=30, seed=11)
    layout = pref.Layout(2, 4)
    masses = pref.regime_masses(agent.log_mass, s.grid, layout, 1.0)
    assert masses[int(pref.regimes(np.array(truth), layout, 1.0))] > 0.9


def test_no_watching_when_the_expert_is_absent_or_after_the_first_step():
    agent = PreferenceLearner("dynamics_equal", settings())
    start(agent, pref.Layout(3, 3), present=False)
    assert agent.decide(1)[0] != "wait"
    start(agent, pref.Layout(3, 3))
    assert agent.decide(2)[0] != "wait"


def test_trust_mixes_expert_and_own_preference_linearly():
    s = settings(resolution=41)
    layout = pref.Layout(2, 3)
    agents = {t: PreferenceLearner("dynamics_equal", s, trust=t) for t in (0.0, 0.5, 1.0)}
    for agent in agents.values():
        watch_many(agent, (0.2, 0.3), s, count=30)
        start(agent, layout)
    expert = pref.posterior_mean(agents[1.0].log_mass, s.grid)
    assert agents[0.0].acting_preference() == pytest.approx(OWN)
    assert agents[1.0].acting_preference() == pytest.approx(expert)
    mixed = 0.5 * pref.option_utilities(expert, layout, 1.0) + 0.5 * pref.option_utilities(
        np.array(OWN), layout, 1.0
    )
    assert agents[0.5].own_values() == pytest.approx(mixed, abs=1e-6)  # values are linear in c


def test_trust_and_copying_are_refused_where_undefined():
    s = settings(resolution=11)
    with pytest.raises(ValueError):
        PreferenceLearner("prior", s, trust=0.5)
    with pytest.raises(ValueError):
        PreferenceLearner("dynamics_equal", s, trust=1.5)
    with pytest.raises(ValueError):
        PreferenceLearner("dynamics_equal", s, act="copy")


def test_acting_copier_takes_the_seen_option_else_its_prediction():
    s = settings(resolution=11)
    agent = PreferenceLearner("copier", s, act="copy")
    start(agent, pref.Layout(1, 4))
    assert agent.decide(1)[0] == "wait"
    agent.observe_expert(1)
    assert agent.decide(2) == ("blue", {"copied": "seen"})
    start(agent, pref.Layout(1, 4), present=False)
    option, parts = agent.decide(1)
    assert parts == {"copied": "predicted"}
    assert option == pref.OPTIONS[int(np.argmax(agent.predict()))]
