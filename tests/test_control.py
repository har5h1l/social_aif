import numpy as np
import pytest

from social_learning.control import expected_information_gain, select_action
from social_learning.inference import ImpossibleEvidence, condition


def brute_force_eig(prior, likelihood):
    total = 0.0
    for o in range(likelihood.shape[1]):
        joint = prior * likelihood[:, o]
        p = joint.sum()
        if p > 0:
            posterior = joint / p
            mask = posterior > 0
            total += p * np.sum(posterior[mask] * np.log(posterior[mask] / prior[mask]))
    return total


def test_eig_matches_expected_kl_divergence():
    rng = np.random.default_rng(0)
    for _ in range(20):
        prior = rng.dirichlet(np.ones(7))
        likelihood = rng.dirichlet(np.ones(3), size=7)
        assert expected_information_gain(prior, likelihood) == pytest.approx(
            brute_force_eig(prior, likelihood)
        )


def test_ties_are_drawn_from_the_tie_stream_and_repeat_for_a_seed():
    values = [1.0, 0.5, 1.0, 1.0 - 1e-9]
    draws = [select_action(values, np.random.default_rng(seed)) for seed in range(40)]
    assert set(draws) == {0, 2, 3}
    assert draws == [select_action(values, np.random.default_rng(seed)) for seed in range(40)]
    assert select_action([0.0, 2.0], np.random.default_rng(1)) == 1


def test_condition_is_exact_and_rejects_zero_evidence():
    posterior, evidence = condition(np.log([0.25, 0.75]), np.log([0.5, 0.1]))
    assert np.exp(posterior) == pytest.approx([0.125 / 0.2, 0.075 / 0.2])
    assert evidence == pytest.approx(np.log(0.2))
    with pytest.raises(ImpossibleEvidence):
        condition(np.log([0.5, 0.5]), np.array([-np.inf, -np.inf]))
