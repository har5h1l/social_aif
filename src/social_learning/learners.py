"""Learners for world learning and preference learning.

Learners are named by what they assume about the expert. No learner receives truth: the
loop passes only permitted records, and oracle values are evaluator calculations in ``loop.py``.
Each episode gets its own tie stream (``start_episode``), so paired learners draw the same ties
whatever happened in earlier episodes.

World learning (map unknown): ``aif_baseline`` ignores the expert; ``copier`` heads where it
last saw the expert heading; ``preference_equal`` assumes the expert wants red;
``preference_inferred`` infers the expert's preference and private belief; ``true_belief``
infers the preference but assumes the expert knows the map. Two optional parts of a world
learner: ``own_cue_accuracy`` gives it private cues of its own about each episode's map (E5),
and ``reliability`` sets the status of the expert's cue accuracy (E10): ``equal`` (assumes the
world's nominal accuracy), ``given`` (told the expert's accuracy at run start, a declared record)
or ``inferred`` (learned across episodes jointly with the expert's preference).

Preference learning (the expert's preference c_E unknown; the learner keeps its own C_F):
``prior`` never updates; ``copier`` is an online conditional-logit predictor that watches
whenever it can; ``dynamics_equal`` explains the expert with the learner's own dynamics;
``dynamics_given`` is given the expert's true dynamics (a reference, not learned).
Preference acquisition: with ``trust`` tau > 0 a Bayesian learner acts on
C_F = tau x E_q[c_E] + (1 - tau) x C_F0; the ``copier`` with ``act = "copy"`` takes the option
it saw the expert take, or else the option it predicts the expert takes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from social_learning.agent import Agent
from social_learning.control import select_action
from social_learning.envs.foraging import ABSENT, Cues, Graph
from social_learning.models import preferences as pref
from social_learning.models import world
from social_learning.planning.si import expert_law, plan_learner

EfeParts = dict[str, Any]

# ---- World learning ----

WORLD_KINDS = ("aif_baseline", "copier", "preference_equal", "preference_inferred", "true_belief")
INFERS_PREFERENCE = ("preference_inferred", "true_belief")
RELIABILITY = ("equal", "given", "inferred")


@dataclass(frozen=True)
class WorldSettings:
    """``cue_accuracy`` is the expert's nominal cue accuracy (what ``equal`` assumes);
    ``expert_cue_accuracies`` the values a run's expert accuracy is drawn from (just the nominal
    value unless the config varies it)."""

    graph: Graph
    steps_per_episode: int
    cue_accuracy: float
    expert_cue_accuracies: tuple[float, ...]
    radius: int
    social_noise: float
    expert_horizon: int
    learner_horizon: int
    reward: float
    move_cost: float

    def law(self) -> world.ExpertLaw:
        return expert_law(self.graph, self.expert_horizon)


class WorldBeliefLearner:
    """Active inference over (map, expert preference, expert private state) with SI planning.

    ``target`` declares the beta target: "joint" (preference and current expert belief) or
    "preference" (the ablation). Knowledge kept across episodes: P(the expert prefers red) and,
    when the expert's cue accuracy is inferred, P(accuracy | preference).

    ``own_cue_accuracy`` (E5): the learner gets its own cues about each episode's map
    (``receive_own_cues`` before the episode) and knows their accuracy. ``reliability`` (E10):
    ``given`` needs ``receive_accuracy`` before its first episode.
    """

    def __init__(
        self,
        settings: WorldSettings,
        *,
        kind: str,
        alpha: float = 1.0,
        beta: float = 1.0,
        target: str = "joint",
        reliability: str = "equal",
        own_cue_accuracy: float | None = None,
    ) -> None:
        if kind not in WORLD_KINDS or kind == "copier":
            raise ValueError(f"unknown world-learning belief learner: {kind}")
        if reliability not in RELIABILITY:
            raise ValueError(f"unknown reliability status {reliability!r}")
        if reliability != "equal" and kind not in ("preference_equal", "preference_inferred"):
            raise ValueError(f"{kind} has no expert cue accuracy to give or infer")
        self.settings, self.kind, self.alpha, self.beta, self.target = (
            settings,
            kind,
            alpha,
            beta,
            target,
        )
        self.reliability, self.own_cue_accuracy = reliability, own_cue_accuracy
        self.p_red = 1.0 if kind == "preference_equal" else 0.5
        self.accuracies: tuple[float, ...] | None = {
            "equal": (settings.cue_accuracy,),
            "given": None,
            "inferred": settings.expert_cue_accuracies,
        }[reliability]
        self.accuracy_table: NDArray[np.float64] | None = None  # P(accuracy | preference)
        if self.accuracies is not None:
            n = len(self.accuracies)
            self.accuracy_table = np.full((2, n), 1.0 / n)
        self.own_cues: Cues | None = None
        self.law = settings.law()

    def receive_accuracy(self, accuracy: float) -> None:
        """Declared record (``reliability = "given"``): the expert's cue accuracy, at run start."""
        self.accuracies, self.accuracy_table = (float(accuracy),), np.ones((2, 1))

    def receive_own_cues(self, cues: Cues) -> None:
        """The learner's own private cues about this episode's map."""
        self.own_cues = cues

    def start_episode(self, *, expert_steps: int, tie_rng: np.random.Generator) -> None:
        """``expert_steps``: how many steps the expert is present this episode (the schedule)."""
        if self.accuracies is None:
            raise ValueError("a given cue accuracy is needed before episode 0")
        self.belief = world.initialize_belief(
            p_red=self.p_red,
            cue_accuracy=self.settings.cue_accuracy,
            expert_knows_map=self.kind == "true_belief",
            accuracies=self.accuracies,
            accuracy_given_preference=self.accuracy_table,
        )
        if self.own_cue_accuracy is not None:
            if self.own_cues is None:
                raise ValueError("a learner with its own cues needs them before each episode")
            self.belief = world.condition_own_cues(
                self.belief, self.own_cues, self.own_cue_accuracy
            )
        self.own_cues = None
        self.expert_steps = 0 if self.kind == "aif_baseline" else expert_steps
        self.tie_rng = tie_rng

    def decide(self, step: int) -> tuple[int, EfeParts]:
        s = self.settings
        decision = plan_learner(
            s.graph,
            self.belief,
            horizon=min(s.learner_horizon, s.steps_per_episode - step + 1),
            expert_law=self.law,
            tie_rng=self.tie_rng,
            alpha=self.alpha,
            beta=self.beta,
            reward=s.reward,
            move_cost=s.move_cost,
            radius=s.radius,
            expert_steps=max(0, self.expert_steps - step + 1),
            noise=s.social_noise,
            target=self.target,
        )
        d = decision.destination
        parts: EfeParts = {
            "reward": float(decision.reward[d]),
            "movement": float(decision.movement[d]),
            "world_information": float(decision.world_information[d]),
            "expert_information": float(decision.expert_information[d]),
            "preference_information": float(decision.preference_information[d]),
            "expert_state_information": float(decision.expert_state_information[d]),
            "weighted_world_information": self.alpha * float(decision.world_information[d]),
            "weighted_expert_information": self.beta * float(decision.expert_information[d]),
            "value": float(decision.action_value[d]),
            "action_values": [
                None if not np.isfinite(v) else float(v) for v in decision.action_value
            ],
        }
        return d, parts

    def observe(
        self, step: int, position: int, local: str, social: int | str
    ) -> dict[str, float | None]:
        present = step <= self.expert_steps
        update = world.condition_observation(
            self.settings.graph,
            self.belief,
            world.Observation(local, social if present else ABSENT),
            learner_position=position,
            expert_law=self.law,
            radius=self.settings.radius,
            expert_present=present,
            social_noise=self.settings.social_noise,
        )
        self.belief = update.belief
        if self.kind in INFERS_PREFERENCE:
            self.p_red = world.expert_red_probability(self.belief)
        if self.reliability == "inferred":
            assert self.accuracy_table is not None
            self.accuracy_table = world.accuracy_given_preference(self.belief, self.accuracy_table)
        return {
            "log_evidence": update.log_evidence,
            "expert_log_evidence": update.social_log_evidence if present else None,
        }

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "map_marginal": world.map_marginal(self.belief).tolist(),
            "p_expert_red": world.expert_red_probability(self.belief),
        }
        if self.reliability == "inferred":
            out["p_expert_accuracy"] = world.accuracy_marginal(self.belief).tolist()
        return out


class WorldCopier:
    """Imitation control: watches the expert leave the hub, then follows it into that arm.

    On an expert-present episode it waits one step at the hub, where the expert's first move is
    visible, then heads to the end of the arm it last saw the expert in. After checking that
    patch, or with no expert, it searches alone (``aif_baseline``). It reads the expert's
    position but has no model of the expert's mind.
    """

    def __init__(
        self, settings: WorldSettings, *, alpha: float = 1.0, own_cue_accuracy: float | None = None
    ) -> None:
        self.settings = settings
        self.alone = WorldBeliefLearner(
            settings,
            kind="aif_baseline",
            alpha=alpha,
            beta=0.0,
            own_cue_accuracy=own_cue_accuracy,
        )
        self.reliability, self.own_cue_accuracy = "equal", own_cue_accuracy

    def receive_own_cues(self, cues: Cues) -> None:
        self.alone.receive_own_cues(cues)

    def start_episode(self, *, expert_steps: int, tie_rng: np.random.Generator) -> None:
        self.alone.start_episode(expert_steps=expert_steps, tie_rng=tie_rng)
        self.watching = expert_steps > 0
        self.target: int | None = None
        self.checked: set[int] = set()
        self.position = 0

    def decide(self, step: int) -> tuple[int, EfeParts]:
        graph = self.settings.graph
        if step == 1 and self.watching:
            return self.position, {"movement": 0.0}
        if self.target is not None and self.target not in self.checked:
            destination = graph.toward(self.position, self.target)
            moved = float(destination != self.position)
            return destination, {"movement": self.settings.move_cost * moved}
        return self.alone.decide(step)

    def observe(
        self, step: int, position: int, local: str, social: int | str
    ) -> dict[str, float | None]:
        graph = self.settings.graph
        self.position = position
        if position in graph.patches:
            self.checked.add(position)
        if isinstance(social, int) and social != 0:
            arm = graph.arm_of(social)
            assert arm is not None
            if graph.patches[arm] not in self.checked:
                self.target = graph.patches[arm]
        return self.alone.observe(step, position, local, social)

    def summary(self) -> dict[str, Any]:
        return self.alone.summary()


WORLD_AGENT_FIELDS = (
    "name",
    "kind",
    "alpha",
    "beta",
    "target",
    "reliability",
    "own_cue_accuracy",
)


def world_learner(agent: dict[str, Any], settings: WorldSettings) -> Any:
    unknown = set(agent) - set(WORLD_AGENT_FIELDS)
    if unknown:
        raise ValueError(f"unknown world-learning agent fields: {sorted(unknown)}")
    kind = agent["kind"]
    alpha, beta = float(agent.get("alpha", 1.0)), float(agent.get("beta", 1.0))
    own = agent.get("own_cue_accuracy")
    own_cue_accuracy = None if own is None else float(own)
    if kind == "copier":
        if "beta" in agent or "reliability" in agent or "target" in agent:
            raise ValueError("the copier has no beta, target or reliability")
        return WorldCopier(settings, alpha=alpha, own_cue_accuracy=own_cue_accuracy)
    return WorldBeliefLearner(
        settings,
        kind=kind,
        alpha=alpha,
        beta=beta,
        target=str(agent.get("target", "joint")),
        reliability=str(agent.get("reliability", "equal")),
        own_cue_accuracy=own_cue_accuracy,
    )


# ---- Preference learning ----

PREFERENCE_KINDS = ("prior", "copier", "dynamics_equal", "dynamics_given")


@dataclass(frozen=True)
class PreferenceSettings:
    grid: pref.PreferenceGrid
    steps_per_episode: int
    wait_cost: float
    learner_rho: float
    expert_rho: float
    expert_gamma: float
    assumed_gamma: float
    observation_noise: float
    learner_preference: tuple[float, float]  # the learner's own C_F = (w, kappa)

    def expert_model(self, *, dynamics_given: bool, models_noise: bool) -> pref.ExpertModel:
        return pref.ExpertModel(
            rho=self.expert_rho if dynamics_given else self.learner_rho,
            gamma=self.assumed_gamma,
            noise=self.observation_noise if models_noise else 0.0,
        )


class PreferenceLearner:
    """One preference-learning agent: acts on its own C_F, explains the expert's choices.

    Its own option values are native neg-EFE under C_F (``Agent.options``). On an expert-present
    episode (path channel) it may first wait one step at the hub to watch the expert's first move;
    watching has no instrumental value here, so a Bayesian learner waits only when
    beta x EIG > wait cost (``watch="always"`` forces it, for the agreement gate). Its posterior over
    c_E is the persistent knowledge on the Agent; it never changes C_F.
    """

    def __init__(
        self,
        kind: str,
        settings: PreferenceSettings,
        *,
        alpha: float = 1.0,
        beta: float = 1.0,
        models_noise: bool = True,
        watch: str = "policy",
        trust: float = 0.0,
        act: str = "own",
    ) -> None:
        if kind not in PREFERENCE_KINDS or watch not in ("policy", "always"):
            raise ValueError(f"unknown preference learner {kind!r} or watch rule {watch!r}")
        if not 0.0 <= trust <= 1.0 or (
            trust > 0 and kind not in ("dynamics_equal", "dynamics_given")
        ):
            raise ValueError("trust must lie in [0, 1] and needs a Bayesian learner")
        if act not in ("own", "copy") or (act == "copy" and kind != "copier"):
            raise ValueError("act = 'copy' is defined for the copier only")
        self.kind, self.settings, self.alpha, self.beta, self.watch = (
            kind,
            settings,
            alpha,
            beta,
            watch,
        )
        self.trust, self.act = trust, act
        grid = settings.grid
        self.agent = Agent.options(
            np.zeros(3), gamma=settings.assumed_gamma, preference_log_mass=grid.uniform_prior()
        )
        self.model = settings.expert_model(
            dynamics_given=kind == "dynamics_given", models_noise=models_noise
        )
        s = 1.0 / settings.learner_rho
        self.copier_prior = settings.assumed_gamma * np.array([0.5, 0.5, -0.25 * s])
        self.copier_theta = self.copier_prior.copy()
        self.copier_data: list[tuple[int, pref.Layout]] = []

    @property
    def log_mass(self) -> NDArray[np.float64]:
        assert self.agent.preference_log_mass is not None
        return self.agent.preference_log_mass

    def start_episode(
        self, layout: pref.Layout, expert_present: bool, tie_rng: np.random.Generator
    ) -> None:
        self.layout, self.expert_present, self.tie_rng = layout, expert_present, tie_rng
        self.watch_information: float | None = None
        self.seen: int | None = None

    def acting_preference(self) -> NDArray[np.float64]:
        """C_F = trust x E_q[c_E] + (1 - trust) x C_F0 (fixed-trust rule; C_F0 if trust = 0)."""
        own = np.asarray(self.settings.learner_preference, dtype=np.float64)
        if self.trust == 0.0:
            return own
        expert = pref.posterior_mean(self.log_mass, self.settings.grid)
        return np.asarray(self.trust * expert + (1.0 - self.trust) * own, dtype=np.float64)

    def own_values(self) -> NDArray[np.float64]:
        """Native neg-EFE of red, blue, stay under the learner's acting C_F."""
        utilities = pref.option_utilities(
            self.acting_preference(), self.layout, self.settings.learner_rho
        )
        self.agent = self.agent.with_utilities(utilities)
        return self.agent.option_values()[1]

    def can_watch(self, step: int) -> bool:
        return self.kind != "prior" and self.expert_present and step == 1

    def decide(self, step: int) -> tuple[str, EfeParts]:
        if self.act == "copy" and not self.can_watch(step):
            return self.copy_choice()
        actions, values = list(pref.OPTIONS), list(self.own_values())
        information = 0.0
        if self.can_watch(step):
            if self.kind != "copier":
                information = pref.watch_information(
                    self.log_mass, self.settings.grid, self.layout, self.model
                )
                self.watch_information = information
            actions.append("wait")
            values.append(-self.settings.wait_cost + max(values) + self.beta * information)
        forced = self.can_watch(step) and (self.kind == "copier" or self.watch == "always")
        choice = select_action(values, self.tie_rng)  # drawn every call, forced or not
        if forced:
            choice = len(actions) - 1
        parts: EfeParts = {
            "action_values": {a: float(v) for a, v in zip(actions, values)},
            "expert_information": information if actions[choice] == "wait" else 0.0,
            "weighted_expert_information": (
                self.beta * information if actions[choice] == "wait" else 0.0
            ),
        }
        return actions[choice], parts

    def copy_choice(self) -> tuple[str, EfeParts]:
        """The option it saw the expert take this episode, else the one it predicts (acquisition copier).

        A seen record names the expert's first move: toward red, toward blue, or still at the hub
        (stay). Ties in the prediction use the tie stream.
        """
        predicted = select_action(list(self.predict()), self.tie_rng)  # drawn every call
        if self.seen is not None:
            return pref.OPTIONS[self.seen], {"copied": "seen"}
        return pref.OPTIONS[predicted], {"copied": "predicted"}

    def predict(self) -> NDArray[np.float64]:
        """Predictive distribution of this episode's expert record (before any update)."""
        if self.kind == "copier":
            scores = self.copier_theta @ _copier_features(self.layout)
            weights = np.exp(scores - scores.max())
            return np.asarray(weights / weights.sum(), dtype=np.float64)
        likelihood = self.model.likelihood(self.settings.grid, self.layout)
        return np.asarray(np.exp(self.log_mass) @ likelihood, dtype=np.float64)

    def observe_expert(self, observed: int) -> float | None:
        """Social learning step: update the explanation of the expert (never C_F0)."""
        self.seen = observed
        if self.kind == "prior":
            return None
        if self.kind == "copier":
            self.copier_data.append((observed, self.layout))
            self.copier_theta = _fit_copier(self.copier_data, self.copier_prior)
            return None
        posterior, log_evidence = pref.condition_on_expert(
            self.log_mass, self.settings.grid, self.layout, self.model, observed
        )
        self.agent = self.agent.with_knowledge(posterior)
        return log_evidence

    def summary(self) -> dict[str, Any]:
        if self.kind == "copier":
            return {"copier_theta": self.copier_theta.tolist()}
        out: dict[str, Any] = pref.summarize(self.log_mass, self.settings.grid)
        masses = pref.regime_masses(self.log_mass, self.settings.grid, self.layout, self.model.rho)
        out.update({f"regime_{name}": float(m) for name, m in zip(pref.OPTIONS, masses)})
        return out


def _copier_features(layout: pref.Layout) -> NDArray[np.float64]:
    """Columns: red, blue, stay. Rows: is-red, is-blue, distance."""
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [layout.red_depth, layout.blue_depth, 0.0]])


def _copier_log_posterior(
    theta: NDArray[np.float64], data: list[tuple[int, pref.Layout]], prior: NDArray[np.float64]
) -> float:
    total = -0.5 * float(np.sum((theta - prior) ** 2))
    for observed, layout in data:
        scores = theta @ _copier_features(layout)
        total += float(
            scores[observed] - scores.max() - np.log(np.exp(scores - scores.max()).sum())
        )
    return total


def _fit_copier(
    data: list[tuple[int, pref.Layout]], prior: NDArray[np.float64], iterations: int = 50
) -> NDArray[np.float64]:
    """MAP conditional-logit weights (standard-normal prior around the prior mean): damped Newton."""
    theta = prior.copy()
    current = _copier_log_posterior(theta, data, prior)
    for _ in range(iterations):
        gradient = -(theta - prior)
        hessian = -np.eye(3)
        for observed, layout in data:
            features = _copier_features(layout)
            scores = theta @ features
            p = np.exp(scores - scores.max())
            p /= p.sum()
            mean = features @ p
            gradient += features[:, observed] - mean
            hessian -= (features * p) @ features.T - np.outer(mean, mean)
        step = -np.linalg.solve(hessian, gradient)
        scale = 1.0
        while scale > 1e-8:
            candidate = theta + scale * step
            value = _copier_log_posterior(candidate, data, prior)
            if value >= current:
                break
            scale /= 2
        if scale <= 1e-8 or float(np.max(np.abs(scale * step))) < 1e-10:
            break
        theta, current = candidate, value
    return theta


def realized_utility(
    preference: tuple[float, float] | NDArray[np.float64],
    ate: str | None,
    moves: int,
    wait_cost: float,
    waited: bool,
) -> float:
    """Food value - kappa x moves - waiting cost, under the given preference (w, kappa)."""
    w, kappa = float(preference[0]), float(preference[1])
    food = {"red": w, "blue": 1.0 - w}.get(ate or "", 0.0)
    return food - kappa * moves - wait_cost * float(waited)
