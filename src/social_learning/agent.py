"""The project Agent: a native pymdp Agent plus persistent knowledge about preferences.

In preference learning every choice is option-level: from the hub an agent takes the path to
red, the path to blue, or stays. The native model has states (hub, ate red, ate blue, stayed),
an identity likelihood, one control factor with the three options, and preferences C equal to
the option values U on the outcome states. With state information gain off, native policy
inference returns neg-EFE = U and q(option) = softmax(gamma * U): the analytical choice law.

``preference_log_mass`` is the persistent knowledge (log posterior over the preference grid) that
carries across episodes. Within-episode beliefs live in the loop, and D is never overwritten.
"""

from __future__ import annotations

from typing import Any, cast

import equinox as eqx
import jax
import numpy as np
from jax import numpy as jnp
from numpy.typing import ArrayLike, NDArray
from pymdp.agent import Agent as NativeAgent

jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]

_STATES = 4  # hub, ate red, ate blue, stayed


def _option_arrays() -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    likelihood = np.eye(_STATES)
    transitions = np.zeros((_STATES, _STATES, 3))
    for option in range(3):
        transitions[1 + option, 0, option] = 1.0
        for outcome in range(1, _STATES):
            transitions[outcome, outcome, option] = 1.0
    hub = np.eye(_STATES)[0]
    return likelihood, transitions, hub


class Agent(NativeAgent):  # type: ignore[misc]
    """Native pymdp Agent with persistent preference knowledge."""

    preference_log_mass: NDArray[np.float64] | None

    def __init__(
        self,
        *,
        preference_log_mass: NDArray[np.float64] | None = None,
        **native: Any,
    ) -> None:
        super().__init__(**native)
        object.__setattr__(self, "preference_log_mass", preference_log_mass)

    @classmethod
    def options(
        cls,
        utilities: ArrayLike,
        *,
        gamma: float,
        stochastic: bool = False,
        preference_log_mass: NDArray[np.float64] | None = None,
    ) -> Agent:
        """Option-level agent whose C makes neg-EFE of (red, blue, stay) equal ``utilities``."""
        likelihood, transitions, hub = _option_arrays()
        return cls(
            A=[jnp.asarray(likelihood)[None]],
            B=[jnp.asarray(transitions)[None]],
            C=[jnp.asarray(_preferences(utilities))[None]],
            D=[jnp.asarray(hub)[None]],
            policies=jnp.arange(3, dtype=jnp.int32).reshape(3, 1, 1),
            num_controls=[3],
            policy_len=1,
            gamma=gamma,
            use_utility=True,
            use_states_info_gain=False,
            use_param_info_gain=False,
            use_inductive=False,
            action_selection="stochastic" if stochastic else "deterministic",
            sampling_mode="full",
            preference_log_mass=preference_log_mass,
        )

    def with_utilities(self, utilities: ArrayLike) -> Agent:
        """Same agent, preferences C replaced for a new layout or belief (D untouched)."""
        C = [jnp.asarray(_preferences(utilities))[None]]
        return cast(Agent, eqx.tree_at(lambda agent: agent.C, self, C))

    def with_knowledge(self, log_mass: NDArray[np.float64]) -> Agent:
        """Same agent with updated persistent preference knowledge."""
        return cast(
            Agent,
            eqx.tree_at(
                lambda agent: agent.preference_log_mass,
                self,
                log_mass,
                is_leaf=lambda value: value is None,
            ),
        )

    def option_values(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Native policy posterior and neg-EFE of (red, blue, stay) at the hub."""
        q_pi, neg_efe = _infer_at_hub(self)
        return np.asarray(q_pi, dtype=np.float64)[0], np.asarray(neg_efe, dtype=np.float64)[0]

    def sample_option(self, q_pi: NDArray[np.float64], seed: int) -> int:
        """Native action sample (stochastic agents) from a seed drawn on a named stream."""
        key = jax.random.split(jax.random.PRNGKey(seed), 1)
        return int(
            np.asarray(self.sample_action(jnp.asarray(q_pi)[None], rng_key=key)).reshape(-1)[0]
        )


@eqx.filter_jit
def _infer_at_hub(agent: Agent) -> tuple[jax.Array, jax.Array]:
    """Native ``infer_policies`` at the hub, compiled once for every agent of the same shape.

    Called eagerly, native policy inference builds a new ``lax.scan`` closure per agent, and JAX
    keeps one compiled copy per closure (about 6 MiB per episode, measured 17 Nov).
    """
    return cast(tuple[jax.Array, jax.Array], agent.infer_policies([agent.D[0][:, None, :]]))


def _preferences(utilities: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(utilities, dtype=np.float64).reshape(3)
    return np.concatenate(([0.0], values))
