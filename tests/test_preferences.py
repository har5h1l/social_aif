import numpy as np
import pytest

from social_learning.agent import Agent
from social_learning.models import preferences as pref
from tests.references import preferences as reference

GRID = pref.PreferenceGrid(41)


def test_native_option_agent_reproduces_the_choice_law_and_keeps_d():
    layout = pref.Layout(2, 4)
    c = np.array([0.7, 0.1])
    agent = Agent.options(pref.option_utilities(c, layout, 0.8), gamma=10.0)
    q, neg_efe = agent.option_values()
    assert neg_efe == pytest.approx(pref.option_utilities(c, layout, 0.8))
    assert q == pytest.approx(pref.choice_probabilities(c, layout, 0.8, 10.0))
    changed = agent.with_utilities([0.0, 0.0, 0.3])
    assert np.asarray(changed.D[0]) == pytest.approx(np.asarray(agent.D[0]))


def test_pragmatic_value_under_the_posterior_equals_value_at_the_mean():
    rng = np.random.default_rng(0)
    probability = rng.dirichlet(np.ones(len(GRID.points)))
    layout = pref.Layout(3, 1)
    expected = probability @ pref.option_utilities(GRID.points, layout, 1.0)
    at_mean = pref.option_utilities(probability @ GRID.points, layout, 1.0)
    assert expected == pytest.approx(at_mean)


@pytest.mark.parametrize("noise,rho", [(0.0, 1.0), (0.2, 0.6)])
def test_observation_likelihood_rows_are_distributions(noise, rho):
    table = pref.ExpertModel(rho=rho, noise=noise).likelihood(GRID, pref.Layout(5, 2))
    assert table.sum(axis=1) == pytest.approx(np.ones(len(GRID.points)))
    assert table.min() >= 0


def test_arrival_probability_matches_simulation():
    rng = np.random.default_rng(1)
    simulated = np.mean([(rng.random(8) < 0.6).sum() >= 5 for _ in range(20000)])
    assert pref.arrival_probability(5, 0.6, 8) == pytest.approx(simulated, abs=0.01)


def test_regimes_and_regime_lines():
    layout = pref.Layout(2, 4)
    assert pref.regimes(np.array([0.9, 0.0]), layout, 1.0) == 0
    assert pref.regimes(np.array([0.1, 0.0]), layout, 1.0) == 1
    assert pref.regimes(np.array([0.5, 0.5]), layout, 1.0) == 2


def test_posterior_settles_on_the_true_regime_like_the_analysis():
    """Section 3 of the analysis: gamma = 10, mass on the true best choice ~0.89 after 10."""
    grid = pref.PreferenceGrid(101)
    model = pref.ExpertModel(gamma=10.0)
    rng = np.random.default_rng(2)
    layouts = pref.layouts()
    masses = []
    for _ in range(40):
        truth = np.array([rng.uniform(0, 1), rng.uniform(0, 0.5)])
        log_mass = grid.uniform_prior()
        for _ in range(10):
            layout = layouts[rng.integers(len(layouts))]
            choice = rng.choice(3, p=pref.choice_probabilities(truth, layout, 1.0, 10.0))
            log_mass, _ = pref.condition_on_expert(log_mass, grid, layout, model, int(choice))
        masses.append(
            np.mean(
                [
                    pref.regime_masses(log_mass, grid, l, 1.0)[pref.regimes(truth, l, 1.0)]
                    for l in layouts
                ]
            )
        )
    assert 0.8 < np.mean(masses) < 0.96


def test_watching_information_falls_as_the_belief_settles():
    model = pref.ExpertModel()
    layout = pref.Layout(3, 3)
    prior = GRID.uniform_prior()
    settled = np.where(
        np.arange(len(GRID.points))
        == int(np.argmin(np.sum((GRID.points - (0.8, 0.1)) ** 2, axis=1))),
        0.0,
        -np.inf,
    )
    assert pref.watch_information(prior, GRID, layout, model) > 0.3
    assert pref.watch_information(settled, GRID, layout, model) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("rho, seed", [(1.0, 0), (0.6, 1), (0.9, 2)])
def test_watching_has_no_instrumental_value_for_a_learner_with_its_own_preference(rho, seed):
    """Brute force: with C_F fixed, no record about c_E can change the learner's best option, so
    the value of information is exactly zero; only beta x EIG can justify watching."""
    grid = pref.PreferenceGrid(9)
    probability = np.random.default_rng(seed).dirichlet(np.full(len(grid.points), 0.3))
    model = pref.ExpertModel(rho=rho, noise=0.1)
    own = [(0.7, 0.1)] * len(grid.points)  # every hypothesis about c_E leaves C_F unchanged
    for layout in (pref.Layout(1, 5), pref.Layout(3, 3), pref.Layout(4, 2)):
        value = reference.value_of_information(
            probability.tolist(),
            own,
            model.likelihood(grid, layout).tolist(),
            layout.red_depth,
            layout.blue_depth,
            rho,
        )
        assert value == pytest.approx(0.0, abs=1e-12)
        assert pref.watch_information(np.log(probability), grid, layout, model) > 0


def test_truncation_probability_is_the_binomial_tail():
    assert pref.truncation_probability(5, 0.6, 19) == pytest.approx(6.4065e-4, rel=1e-3)
    assert pref.truncation_probability(3, 1.0, 2) == 1.0
    assert pref.truncation_probability(0, 0.5, 0) == 0.0


@pytest.mark.parametrize(
    "red,blue,expected",
    [(1, 5, [1.0, 0.0, 0.0]), (4, 2, [0.0, 1.0, 0.0]), (3, 3, [0.5, 0.5, 0.0])],
)
def test_nearest_food_expert_takes_the_closer_food_and_never_stays(red, blue, expected):
    assert pref.nearest_food_choice(pref.Layout(red, blue)) == pytest.approx(expected)


def test_record_law_of_a_fixed_choice_counts_slips_as_staying():
    table = pref.record_probabilities(np.array([[1.0, 0.0, 0.0]]), 0.6, 0.0)
    assert table[0] == pytest.approx([0.6, 0.0, 0.4])
    noisy = pref.record_probabilities(np.array([[0.5, 0.5, 0.0]]), 1.0, 0.2)
    assert noisy[0] == pytest.approx([0.45, 0.45, 0.1])
