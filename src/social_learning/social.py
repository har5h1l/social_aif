"""A learner that explains the expert: it assumes the expert is a forager like itself.

It keeps an exact joint belief q(h) over 72 hypotheses about each episode: what the expert wants (2),
the map (6) and the expert's cue (6). Everything it sees is a likelihood over them:

    prior          q(h) = P(wants) P(map) P(expert cue | map)
    its own cue    q(h) ∝ q(h) A_cue[cue, map]
    the expert     q(h) ∝ q(h) A_expert[action, h]
    its own patch  q(h) ∝ q(h) A_patch[content, map, cell]

What it does not infer is a fixed assumption (``Assumptions``). Evidence that is impossible under
every hypothesis raises: there is no probability floor.

With a limited ``View`` the learner does not see every move of the expert, so where the expert is
becomes uncertain too. It then keeps the joint q(h, expert's state) (``expert_states``), and

    an unseen move  q(h, s') = sum_s q(h, s) P(a | s, h) [a leads s to s'] [s' out of view]
    a seen move     the same with the action and cell that were seen

The ``[s' out of view]`` factor is the evidence of not seeing the expert where it could have been
seen: with ``near``, and with ``near_watch`` in a step in which the learner watched. Otherwise not
seeing says nothing, because it depends only on the learner's own action.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from social_learning.agent import Agent
from social_learning.env import MAPS, NO_CUE, START, STAY, WATCH, Layout, Observation, View
from social_learning.expert_model import (
    CONTENTS,
    EXPERT_CUE,
    EXPERT_START,
    WANTS,
    A_expert,
    A_expert_states,
    Assumptions,
    B_expert,
    ExpertState,
    expert_start,
    imagined_moves,
    imagined_paths,
    move_expert,
)
from social_learning.maths import ImpossibleEvidence, condition, log, logsumexp, softmax
from social_learning.model import CUE, FIRST, MAP, PATCH, Floats, Model
from social_learning.planning import plan, plan_alone, plan_in_view


@dataclass(frozen=True)
class SocialBelief:
    """The learner's belief during an episode."""

    log_q: Floats  # [h]
    expert_state: ExpertState
    cell: int
    steps_left: int
    expert_score: float = 0.0  # log probability of the expert's last action, before it was seen
    patch_score: float = 0.0  # log probability of the learner's own last patch
    expert_states: Floats | None = None  # [h, cell, visited, fed], only with a limited view
    watched: bool = False  # the learner's action in this step is WATCH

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
        """Where the expert is; with a limited view, the cell it is most probably in."""
        if self.expert_states is None:
            return int(self.expert_state.cell)
        return int(self.expert_states.sum(axis=(0, 2, 3)).argmax())


@dataclass(frozen=True)
class SocialLearner(Agent):
    """Every learner that explains the expert is this class with other settings."""

    model: Model  # its own
    assumptions: Assumptions
    social_curiosity: bool
    log_wants: Floats  # what the expert wants, carried from episode to episode
    view: View = View()  # what it sees of the expert's moves

    @classmethod
    def new(
        cls, model: Model, assumptions: Assumptions, social_curiosity: bool, view: View = View()
    ) -> SocialLearner:
        priors = {
            "inferred": np.full(2, 0.5),
            "equal": np.eye(2)[model.wants],
            "given": np.zeros(2),  # no belief until ``told``: any evidence before that raises
        }
        log_wants = log(priors[assumptions.preference])
        return cls(model, assumptions, social_curiosity, log_wants, view)

    def told(self, wants: int) -> SocialLearner:
        """The same learner, told what the expert wants."""
        return replace(self, log_wants=log(np.eye(2)[wants]))

    def begin(self, layout: Layout) -> SocialLearner:
        return replace(self, model=self.model.on(layout))

    # ---- Inference ----

    def prior(self) -> SocialBelief:
        log_map, log_cue = log(self.model.D[MAP]), log(self.assumptions.A_expert_cue)
        log_q = self.log_wants[WANTS] + log_map[CONTENTS] + log_cue[EXPERT_CUE, CONTENTS]
        states = None
        if self.view.limited:
            states = expert_start() * np.exp(log_q)[:, None, None, None]
        return SocialBelief(log_q, EXPERT_START, cell=START, steps_left=0, expert_states=states)

    def infer_states(self, observation: Observation, prior: SocialBelief) -> SocialBelief:
        if self.view.limited:
            return self._infer_in_view(observation, prior)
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

    def _infer_in_view(self, seen: Observation, prior: SocialBelief) -> SocialBelief:
        """``infer_states`` with a limited view: the joint over h and the expert's state.

        The expert moves at every step, seen or not. After the learner has eaten its food the
        episode is over and nothing more is inferred about the expert.
        """
        A, assumed = self.model.A, self.assumptions
        assert prior.expert_states is not None
        states, expert_score = prior.expert_states, 0.0
        if seen.cue != NO_CUE:
            states = states * A[CUE][seen.cue, :, FIRST][CONTENTS][:, None, None, None]
            states = _normalised(states)
        if prior.steps_left > 0 and not seen.finished:
            moved = move_expert(
                self.model.layout, assumed.expert, assumed.unexplained, states, prior.steps_left
            )
            if seen.expert_action is None:
                after = moved.sum(axis=0)
                if self.view.kind == "near" or self.view.kind == "near_watch" and prior.watched:
                    after = after * ~self.view.near(seen.cell)[None, :, None, None]
            else:
                after = np.zeros_like(states)
                cell = seen.expert_cell
                after[:, cell] = moved[seen.expert_action, :, cell]
            expert_score = float(np.log(after.sum())) if after.any() else -np.inf
            states = _normalised(after)
        patch = A[PATCH][seen.patch, :, seen.cell][CONTENTS][:, None, None, None]
        total = (states * patch).sum()
        patch_score = float(np.log(total)) if total > 0 else -np.inf
        states = _normalised(states * patch)
        log_q = log(states.sum(axis=(1, 2, 3)))
        return SocialBelief(
            log_q,
            prior.expert_state,
            seen.cell,
            seen.steps_left,
            expert_score,
            patch_score,
            expert_states=states,
        )

    def update_empirical_prior(self, action: int, belief: SocialBelief) -> SocialBelief:
        """Remembers whether it watched, which decides what not seeing the expert means."""
        return replace(belief, watched=action == WATCH) if self.view.limited else belief

    def A_expert(self, belief: SocialBelief) -> Floats:
        """P(expert's next action | h), as [action, h], under this learner's assumptions."""
        assumed = self.assumptions
        if belief.expert_states is not None:
            return A_expert_states(
                self.model.layout,
                assumed.expert,
                assumed.unexplained,
                belief.expert_states,
                belief.steps_left,
            )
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
        if belief.expert_states is not None:
            values = self._plan_in_view(belief, ahead)
        elif assumed.foresee_expert:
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

    def _plan_in_view(self, belief: SocialBelief, ahead: int) -> Floats:
        """With a limited view: every hypothesis and expert state still held, each with the moves
        it is imagined to make. Without look-ahead on the expert, watching is worth staying."""
        assumed, states = self.assumptions, belief.expert_states
        assert states is not None
        if not assumed.foresee_expert:
            values = plan_alone(self.model, belief.cell, belief.maps, ahead)
            return np.append(values, values[STAY]) if self.view.watches else values
        held = states > 0
        hypothesis, moves, cells = imagined_paths(
            self.model.layout, assumed.expert, held, belief.steps_left
        )
        return plan_in_view(
            self.model,
            belief.cell,
            states[held],
            CONTENTS[hypothesis],
            moves[:, :ahead],
            cells[:, :ahead],
            self.view,
            self.social_curiosity,
        )

    # ---- Between episodes ----

    def learn(self, belief: SocialBelief) -> SocialLearner:
        """Keep what the episode taught about the expert's preference; the rest is redrawn."""
        by_want = belief.log_q.reshape(2, -1)
        return replace(self, log_wants=np.array([logsumexp(row) for row in by_want]))


def _normalised(states: Floats) -> Floats:
    """Divide by the total. Evidence that is impossible under every hypothesis raises."""
    total = states.sum()
    if not total > 0:
        raise ImpossibleEvidence("the observation has probability zero under the current belief")
    return np.asarray(states / total)
