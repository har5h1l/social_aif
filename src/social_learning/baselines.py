"""The learners that do not explain the expert's mind.

*Reads reactions* learns from where the expert eats or leaves. *Counts colours* only watches, on a map
it is told, so it has no policy.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from social_learning.agent import Agent
from social_learning.env import (
    ACTIONS,
    EAT,
    EMPTY,
    MAPS,
    NO_CUE,
    NO_PATCH,
    START,
    Layout,
    Observation,
    destination,
    toward,
)
from social_learning.maths import condition, log, logsumexp, softmax
from social_learning.model import CUE, FIRST, MAP, PATCH, Floats, Model
from social_learning.planning import plan_alone

# ---- Reads reactions ----

SLIPS = np.array([0.01, 0.05, 0.10, 0.20])
"""The rates at which the expert might eat what it does not eat, or leave what it does."""


@dataclass(frozen=True)
class ReactionBelief:
    """Belief over [map, colour the expert eats, slip rate], and the visit it is watching."""

    log_q: Floats  # [map, colour, slip rate]
    expert_cell: int
    visiting: bool  # the expert is on a patch
    ate: bool  # and has eaten there on this visit
    cell: int
    steps_left: int

    @property
    def maps(self) -> Floats:
        return np.asarray(np.exp(self.log_q).sum(axis=(1, 2)))

    @property
    def wants(self) -> Floats:
        return np.asarray(np.exp(self.log_q).sum(axis=(0, 2)))


@dataclass(frozen=True)
class ReadsReactions(Agent):
    """Learns from where the expert eats or leaves, without modelling its beliefs or plans.

    It assumes the expert eats one colour, except for slips. A visit to a patch gives one piece of
    evidence: the expert ate, or it left without eating. A visit the episode cuts off gives none.
    """

    model: Model
    log_habit: Floats  # [colour, slip rate], carried from episode to episode

    @classmethod
    def new(cls, model: Model) -> ReadsReactions:
        return cls(model, np.full((2, len(SLIPS)), -np.log(2 * len(SLIPS))))

    def begin(self, layout: Layout) -> ReadsReactions:
        return replace(self, model=self.model.on(layout))

    def prior(self) -> ReactionBelief:
        log_map = log(self.model.D[MAP])
        return ReactionBelief(
            log_q=log_map[:, None, None] + self.log_habit,
            expert_cell=START,
            visiting=False,
            ate=False,
            cell=START,
            steps_left=0,
        )

    def infer_states(self, observation: Observation, prior: ReactionBelief) -> ReactionBelief:
        belief = prior
        if observation.cue != NO_CUE:
            cue = self.model.A[CUE][observation.cue, :, FIRST]
            belief = self._learn(belief, cue[:, None, None])
        if observation.expert_action is not None:
            belief = self._see_expert(belief, observation.expert_action)
        if observation.patch != NO_PATCH:
            patch = self.model.A[PATCH][observation.patch, :, observation.cell]
            belief = self._learn(belief, patch[:, None, None])
        return replace(belief, cell=observation.cell, steps_left=observation.steps_left)

    def _see_expert(self, belief: ReactionBelief, action: int) -> ReactionBelief:
        cell = destination(belief.expert_cell, action)
        if belief.visiting and cell != belief.expert_cell:
            if not belief.ate:
                belief = self._learn(belief, 1.0 - self._eats(belief.expert_cell))
            belief = replace(belief, visiting=False, ate=False)
        if action == EAT and not belief.ate:
            belief = replace(self._learn(belief, self._eats(cell)), ate=True)
        return replace(belief, expert_cell=cell, visiting=cell in self.model.layout)

    def _eats(self, cell: int) -> Floats:
        """P(it eats on a visit to this patch | map, colour, slip rate)."""
        label = MAPS[:, self.model.layout.index(cell)]
        liked = label[:, None] == np.arange(2)
        return np.where(liked[:, :, None], 1.0 - SLIPS, SLIPS)

    def _learn(self, belief: ReactionBelief, likelihood: Floats) -> ReactionBelief:
        return replace(belief, log_q=condition(belief.log_q, log(likelihood))[0])

    def infer_policies(self, belief: ReactionBelief) -> tuple[Floats, Floats]:
        """Plans as if the expert will show it nothing more."""
        traits = self.model.traits
        ahead = traits.ahead(belief.steps_left)
        values = plan_alone(self.model, belief.cell, belief.maps, ahead)
        return softmax(values, traits.gamma), values

    def learn(self, belief: ReactionBelief) -> ReadsReactions:
        """Keep the colour and the slip rate. A visit still open gives no evidence."""
        habit = np.array(
            [[logsumexp(cell) for cell in row] for row in belief.log_q.transpose(1, 2, 0)]
        )
        return replace(self, log_habit=habit)


# ---- Counts colours ----


@dataclass(frozen=True)
class CountBelief:
    eaten: tuple[int, int]  # how often it has seen the expert eat red and blue
    contents: int  # the map, which it is told
    expert_cell: int = START

    @property
    def favourites(self) -> list[int]:
        """The colour eaten most, or both when they are equal."""
        return [colour for colour in range(2) if self.eaten[colour] == max(self.eaten)]

    @property
    def wants(self) -> Floats:
        return np.isin(np.arange(2), self.favourites) / len(self.favourites)


@dataclass(frozen=True)
class CountsColours(Agent):
    """The simple baseline on a known map: the expert wants the colour it has eaten most, and takes a
    shortest path to it."""

    layout: Layout
    eaten: tuple[int, int] = (0, 0)

    def begin(self, layout: Layout) -> CountsColours:
        return replace(self, layout=layout)

    def prior(self) -> CountBelief:
        return CountBelief(self.eaten, NO_CUE)

    def infer_states(self, observation: Observation, prior: CountBelief) -> CountBelief:
        if observation.cue != NO_CUE:
            return replace(prior, contents=observation.cue)
        if observation.expert_action is None:
            return prior
        cell = destination(prior.expert_cell, observation.expert_action)
        eaten = list(prior.eaten)
        if observation.expert_action == EAT:
            label = MAPS[prior.contents, self.layout.index(cell)]
            if label != EMPTY:
                eaten[label] += 1
        return replace(prior, eaten=(eaten[0], eaten[1]), expert_cell=cell)

    def predict_expert(self, belief: CountBelief) -> Floats:
        """One prediction per favourite, [favourite, action]: with two it guesses between them.

        Each is even over the shortest-path moves to that colour, and eating once there.
        """
        predictions = []
        for colour in belief.favourites:
            target = self.layout[int(np.flatnonzero(MAPS[belief.contents] == colour)[0])]
            moves = toward(belief.expert_cell, target)
            if belief.expert_cell == target:
                moves = np.arange(ACTIONS) == EAT
            predictions.append(moves / moves.sum())
        return np.array(predictions)

    def learn(self, belief: CountBelief) -> CountsColours:
        return replace(self, eaten=belief.eaten)
