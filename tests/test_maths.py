import numpy as np
import pytest

from social_learning.maths import prospective_information


def test_correlated_targets_and_duplicate_record_match_posterior_kl() -> None:
    # W and E are correlated; the two observation coordinates are identical copies.
    joint = np.zeros((2, 2, 2, 2))
    joint[0, 0, 0, 0] = 0.4
    joint[0, 1, 1, 1] = 0.1
    joint[1, 0, 0, 0] = 0.1
    joint[1, 1, 1, 1] = 0.4
    result = prospective_information(
        joint,
        world_parameter=(0,),
        expert_parameter=(1,),
        observation=(2, 3),
        cost=2,
        alpha=2,
        beta=3,
    )
    prior = joint.sum(axis=(2, 3))
    expected = 0.0
    for y in range(2):
        masses = joint[:, :, y, y]
        probability = masses.sum()
        posterior = masses / probability
        mask = posterior > 0
        expected += probability * np.sum(posterior[mask] * np.log(posterior[mask] / prior[mask]))
    assert result.total == pytest.approx(expected)
    assert result.chain_residual == pytest.approx(0, abs=1e-14)
    assert result.score == pytest.approx(
        2 - 2 * result.world_parameter - 3 * result.expert_parameter_given_world
    )
    single = prospective_information(
        joint.sum(axis=3), world_parameter=(0,), expert_parameter=(1,), observation=(2,)
    )
    assert single.total == pytest.approx(result.total)
    assert result.expert_parameter_given_world > 0


def test_isolated_known_targets_and_invalid_laws() -> None:
    joint = np.zeros((1, 2, 2))
    joint[0, 0, 0] = joint[0, 1, 1] = 0.5
    result = prospective_information(
        joint, world_parameter=(0,), expert_parameter=(1,), observation=(2,)
    )
    assert result.world_parameter == pytest.approx(0)
    assert result.expert_parameter_given_world == pytest.approx(np.log(2))
    with pytest.raises(ValueError):
        prospective_information(
            joint * 2, observation=(2,), world_parameter=(0,), expert_parameter=(1,)
        )
    with pytest.raises(ValueError):
        prospective_information(
            joint, observation=(2,), world_parameter=(0,), expert_parameter=(0, 1)
        )
    with pytest.raises(ValueError):
        prospective_information(
            joint, observation=(2,), world_parameter=(0,), expert_parameter=(1,), beta=-1
        )


def test_world_only_information_and_independent_record() -> None:
    world = np.array([[0.5, 0.0], [0.0, 0.5]])
    result = prospective_information(world, world_state=(0,), observation=(1,))
    assert result.world_state_given_parameter == pytest.approx(np.log(2))
    assert result.expert_parameter_given_world == 0
    independent = prospective_information(
        np.full((2, 2), 0.25), expert_parameter=(0,), observation=(1,)
    )
    assert independent.total == pytest.approx(0, abs=1e-14)
