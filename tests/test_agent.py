import numpy as np

from social_learning.agent import Agent, _infer_at_hub


def test_new_agents_of_one_shape_reuse_one_compiled_policy_inference():
    """A fresh agent per episode must not add a compiled copy (memory grew ~6 MiB per episode)."""
    knowledge = np.zeros(4)
    Agent.options([0.1, 0.2, 0.0], gamma=10.0, preference_log_mass=knowledge).option_values()
    compiled = _infer_at_hub._cached._cache_size()
    for utilities in ([0.5, -0.2, 0.0], [-0.1, 0.3, 0.0]):
        agent = Agent.options(utilities, gamma=10.0, preference_log_mass=knowledge)
        q_pi, neg_efe = agent.with_knowledge(knowledge + 1.0).option_values()
        assert np.allclose(neg_efe, utilities)
        assert np.allclose(q_pi, np.exp(10 * neg_efe) / np.exp(10 * neg_efe).sum())
    assert _infer_at_hub._cached._cache_size() == compiled
