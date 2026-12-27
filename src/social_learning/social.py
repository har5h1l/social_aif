"""A learner that explains the expert: it assumes the expert is a forager like itself.

It keeps an exact joint belief q(h) over 72 hypotheses about each episode: what the expert wants (2),
the map (6) and the expert's cue (6). Everything it sees is a likelihood over them:

    prior          q(h) = P(wants) P(map) P(expert cue | map)
    its own cue    q(h) ∝ q(h) A_cue[cue, map]
    the expert     q(h) ∝ q(h) A_expert[action, h]
    its own patch  q(h) ∝ q(h) A_patch[content, map, cell]

What it does not infer is a fixed assumption (``Assumptions``). Evidence that is impossible under
every hypothesis raises: there is no probability floor.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from social_learning.agent import Agent
from social_learning.env import MAPS, NO_CUE, START, Layout, Observation
from social_learning.expert_model import (
    CONTENTS,
    EXPERT_CUE,
    EXPERT_START,
    WANTS,
    A_expert,
    Assumptions,
    B_expert,
    ExpertState,
    imagined_moves,
)
from social_learning.maths import condition, log, logsumexp, softmax
from social_learning.model import CUE, FIRST, MAP, PATCH, Floats, Model
from social_learning.planning import plan, plan_alone


@dataclass(frozen=True)
class SocialBelief:
    """The learner's belief during an episode."""

    log_q: Floats  # [h]
    expert_state: ExpertState
    cell: int
    steps_left: int
    expert_score: float = 0.0  # log probability of the expert's last action, before it was seen
    patch_score: float = 0.0  # log probability of the learner's own last patch

    @property
    def joint(self) -> Floats:
        """q(expert wants, map, expert's cue)."""
        return np.exp(self.log_q).reshape(2, len(MAPS), len(MAPS))

    @property
    def maps(self) -> Floats:
        return np.asarray(self.joint.sum(axis=(0, 2)))

    @property
    def wants(self) -> Floats:
        return np.asarray(self.joint.sum(axis=(1, 2)))

    @property
    def expert_cues(self) -> Floats:
        return np.asarray(self.joint.sum(axis=(0, 1)))

    @property
    def cue_right(self) -> float:
        """Probability that the expert's cue shows the true map, whichever it is."""
        return float(np.trace(self.joint.sum(axis=0)))

    @property
    def expert_cell(self) -> int:
        return int(self.expert_state.cell)


@dataclass(frozen=True)
class SocialLearner(Agent):
    """Every learner that explains the expert is this class with other settings."""

    model: Model  # its own
    assumptions: Assumptions
    social_curiosity: bool
    log_wants: Floats  # what the expert wants, carried from episode to episode

    @classmethod
    def new(cls, model: Model, assumptions: Assumptions, social_curiosity: bool) -> SocialLearner:
        priors = {
            "inferred": np.full(2, 0.5),
            "equal": np.eye(2)[model.wants],
            "given": np.zeros(2),  # no belief until ``told``: any evidence before that raises
        }
        return cls(model, assumptions, social_curiosity, log(priors[assumptions.preference]))

    def told(self, wants: int) -> SocialLearner:
        """The same learner, told what the expert wants."""
        return replace(self, log_wants=log(np.eye(2)[wants]))

    def begin(self, layout: Layout) -> SocialLearner:
        return replace(self, model=self.model.on(layout))

    # ---- Inference ----

    def prior(self) -> SocialBelief:
        log_map, log_cue = log(self.model.D[MAP]), log(self.assumptions.A_expert_cue)
        log_q = self.log_wants[WANTS] + log_map[CONTENTS] + log_cue[EXPERT_CUE, CONTENTS]
        return SocialBelief(log_q, EXPERT_START, cell=START, steps_left=0)

    def infer_states(self, observation: Observation, prior: SocialBelief) -> SocialBelief:
        A, seen = self.model.A, observation
        log_q, expert_state, expert_score = prior.log_q, prior.expert_state, 0.0
        if seen.cue != NO_CUE:
            log_q, _ = condition(log_q, log(A[CUE][seen.cue, :, FIRST])[CONTENTS])
        if seen.expert_action is not None:
            log_q, expert_score = condition(log_q, log(self.A_expert(prior)[seen.expert_action]))
            expert_state = B_expert(self.model.layout, expert_state, seen.expert_action)
        log_q, patch_score = condition(log_q, log(A[PATCH][seen.patch, :, seen.cell])[CONTENTS])
        return SocialBelief(
            log_q, expert_state, seen.cell, seen.steps_left, expert_score, patch_score
        )

    def A_expert(self, belief: SocialBelief) -> Floats:
        """P(expert's next action | h), as [action, h], under this learner's assumptions."""
        assumed = self.assumptions
        return A_expert(
            self.model.layout,
            assumed.expert,
            assumed.unexplained,
            belief.expert_state,
            belief.steps_left,
        )

    def predict_expert(self, belief: SocialBelief) -> Floats:
        """The learner's probability for each of the expert's next actions."""
        return np.asarray(self.A_expert(belief) @ np.exp(belief.log_q))

    # ---- Planning ----

    def infer_policies(self, belief: SocialBelief) -> tuple[Floats, Floats]:
        """Plans with what each hypothesis says the expert will still do."""
        traits, assumed = self.model.traits, self.assumptions
        ahead = traits.ahead(belief.steps_left)
        if assumed.foresee_expert:
            held = belief.log_q > -np.inf
            moves = imagined_moves(
                self.model.layout, assumed.expert, belief.expert_state, belief.steps_left
            )
            values = plan(
                self.model,
                belief.cell,
                np.exp(belief.log_q[held]),
                CONTENTS[held],
                moves[held, :ahead],
                self.social_curiosity,
            )
        else:
            values = plan_alone(self.model, belief.cell, belief.maps, ahead)
        return softmax(values, traits.gamma), values

    # ---- Between episodes ----

    def learn(self, belief: SocialBelief) -> SocialLearner:
        """Keep what the episode taught about the expert's preference; the rest is redrawn."""
        by_want = belief.log_q.reshape(2, -1)
        return replace(self, log_wants=np.array([logsumexp(row) for row in by_want]))
