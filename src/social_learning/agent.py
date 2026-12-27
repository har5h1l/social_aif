"""What every agent does each step, and the forager: the expert and the solitary learner.

``Agent`` names the steps as pymdp does. ``Forager`` is the one that watches nobody: pymdp updates
its belief with the arrays of its ``Model``, and it looks up the planner's values for that belief.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, cast

import equinox as eqx
import jax
import numpy as np
from jax import numpy as jnp
from pymdp.agent import Agent as PymdpAgent

from social_learning.env import ACTIONS, NO_CUE, Layout, Observation
from social_learning.maths import choose, softmax
from social_learning.model import CELL, MAP, Floats, Model, Traits, forager_model
from social_learning.planning import action_values, knowledge

jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]


class Agent:
    """One agent in a sequence of episodes. In each: ``begin`` on the layout, start from ``prior``, then
    ``infer_states``, ``infer_policies``, ``sample_action`` and ``update_empirical_prior`` at every
    step, and ``learn`` at the end. Agents never change: each method returns a new agent or belief.
    """

    def begin(self, layout: Layout) -> Any:
        """The same agent on another layout."""
        raise NotImplementedError

    def prior(self) -> Any:
        """The belief before the first observation."""
        raise NotImplementedError

    def infer_states(self, observation: Observation, prior: Any) -> Any:
        """The belief after an observation."""
        raise NotImplementedError

    def infer_policies(self, belief: Any) -> tuple[Floats, Floats]:
        """Action probabilities, and action values (minus expected free energy)."""
        raise NotImplementedError

    def sample_action(self, q_pi: Floats, rng: np.random.Generator) -> int:
        return choose(q_pi, rng.random())

    def update_empirical_prior(self, action: int, belief: Any) -> Any:
        """The belief about the next hidden states. Unchanged when only fixed things are hidden."""
        return belief

    def learn(self, belief: Any) -> Any:
        """The agent for the next episode, with what this one taught it. By default nothing."""
        return self


@dataclass(frozen=True)
class Belief:
    """A forager's belief: pymdp's ``qs``, the cue it started from, and the steps left."""

    qs: list[jax.Array]
    steps_left: int = 0
    cue: int = NO_CUE

    @property
    def maps(self) -> Floats:
        """q(map)."""
        return np.asarray(self.qs[MAP], dtype=np.float64).reshape(-1)

    @property
    def cell(self) -> int:
        return int(np.argmax(self.qs[CELL]))

    @property
    def known(self) -> int:
        """The state of knowledge. pymdp clips, which leaves about 1e-15 on maps ruled out."""
        return knowledge(self.maps > 1e-9)


@dataclass(frozen=True)
class Forager(Agent):
    """The expert and *alone*."""

    model: Model
    pymdp: PymdpAgent

    def begin(self, layout: Layout) -> Forager:
        return forager(layout, self.model.wants, self.model.traits)

    def prior(self) -> Belief:
        return Belief(self.pymdp.D)

    def infer_states(self, observation: Observation, prior: Belief) -> Belief:
        seen = (observation.cue, observation.patch, observation.cell, int(observation.finished))
        return Belief(
            qs=_infer_states(self.pymdp, [jnp.array([[index]]) for index in seen], prior.qs),
            steps_left=observation.steps_left,
            cue=prior.cue if observation.cue == NO_CUE else observation.cue,
        )

    def infer_policies(self, belief: Belief) -> tuple[Floats, Floats]:
        """Plans to the horizon or the end of the episode."""
        traits = self.model.traits
        ahead = traits.ahead(belief.steps_left)
        table = action_values(self.model.layout, traits)
        values = table[self.model.wants, belief.cue, ahead - 1, belief.known, belief.cell].copy()
        return softmax(values, traits.gamma), values

    def update_empirical_prior(self, action: int, belief: Belief) -> Belief:
        actions = jnp.full((1, len(self.pymdp.B)), action)
        return replace(belief, qs=_predict_states(self.pymdp, actions, belief.qs))


@lru_cache(maxsize=None)
def forager(layout: Layout, wants: int, traits: Traits) -> Forager:
    """One forager per layout, preference and traits. It never changes, so it is built once."""
    model = forager_model(layout, wants, traits)
    return Forager(model, _pymdp_agent(model))


# ---- pymdp ----


def _pymdp_agent(model: Model) -> PymdpAgent:
    """The model as 64-bit JAX arrays, with one action shared by every factor."""
    factors = len(model.B)
    arrays = {
        name: [jnp.asarray(array, dtype=jnp.float64) for array in getattr(model, name)]
        for name in "ABCD"
    }
    return PymdpAgent(
        **arrays,
        A_dependencies=[list(factors) for factors in model.A_dependencies],
        B_dependencies=[list(factors) for factors in model.B_dependencies],
        num_controls=[ACTIONS] * factors,
        policies=jnp.repeat(jnp.arange(ACTIONS)[:, None, None], factors, axis=2),
        gamma=model.traits.gamma,
    )


@eqx.filter_jit
def _infer_states(
    agent: PymdpAgent, outcomes: list[jax.Array], prior: list[jax.Array]
) -> list[jax.Array]:
    """pymdp's state inference, compiled once: new layouts change arrays, not shapes."""
    return cast(list[jax.Array], agent.infer_states(outcomes, empirical_prior=prior))


@eqx.filter_jit
def _predict_states(agent: PymdpAgent, action: jax.Array, qs: list[jax.Array]) -> list[jax.Array]:
    """pymdp's prediction of the next hidden states after an action, compiled once."""
    return cast(list[jax.Array], agent.update_empirical_prior(action, qs))
