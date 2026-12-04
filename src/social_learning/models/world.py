"""World learning: the learner's joint belief over (map, expert preference, expert cues, expert
cue accuracy).

Each hypothesis also carries the map belief that expert would hold, which it forms from its cues
with that hypothesis's accuracy and updates from its own patch observations. The learner sees
only its own patch observation and, when the expert is present, the social symbol (its position
within view, else OUT_OF_VIEW) through the matched noisy channel. A learner may also get private
cues of its own at the start of an episode (``condition_own_cues``).

The accuracy axis lists the cue accuracies the learner considers: one value when the accuracy
is equal (assumed) or given, several when it is inferred. With one value the hypotheses, their
order and every mass are those of the (map, preference, cues) space. ``preference_equal`` (the
expert wants red) is the slice ``p_red = 1``; ``preference_inferred`` keeps both preferences;
``true_belief`` assumes the expert knows the map.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from numpy.typing import NDArray

from social_learning.envs.foraging import (
    ABSENT,
    CUE_VECTORS,
    MAPS,
    NO_PATCH,
    PREFERENCES,
    Cues,
    Graph,
    Map,
    Preference,
    cue_probability,
    local_label,
    social_observation,
)
from social_learning.inference import ImpossibleEvidence
from social_learning.maths import logsumexp

HYPOTHESES: tuple[tuple[Map, Preference, Cues], ...] = tuple(
    product(MAPS, PREFERENCES, CUE_VECTORS)
)
BASE = len(HYPOTHESES)  # (map, preference, cues) hypotheses per accuracy value


@lru_cache(maxsize=None)
def hypotheses(accuracies: tuple[float, ...]) -> tuple[tuple[Map, Preference, Cues, float], ...]:
    """(map, preference, cues, accuracy) in order; the accuracy index varies fastest."""
    return tuple(product(MAPS, PREFERENCES, CUE_VECTORS, accuracies))


def _accuracies(belief: WorldBelief) -> int:
    return len(belief.log_mass) // BASE


@dataclass(frozen=True)
class ExpertBelief:
    """The expert's private map belief and position."""

    position: int
    map_mass: tuple[float, ...]


ExpertLaw = Callable[[ExpertBelief, Preference], int]


@dataclass(frozen=True)
class Observation:
    """What the learner sees after a step: its patch label and the expert's position if visible."""

    local: str
    social: int | str


@dataclass(frozen=True)
class WorldBelief:
    """Normalized log masses over HYPOTHESES, each hypothesis's expert belief, and the clock."""

    log_mass: NDArray[np.float64]
    expert_beliefs: tuple[ExpertBelief, ...]
    learner_position: int = 0
    step: int = 0


@dataclass(frozen=True)
class WorldUpdate:
    belief: WorldBelief
    log_evidence: float
    social_log_evidence: float


def initialize_expert(cues: Cues, accuracy: float = 0.8) -> ExpertBelief:
    likelihood = [cue_probability(map_, cues, accuracy) for map_ in MAPS]
    total = sum(likelihood)
    return ExpertBelief(0, tuple(value / total for value in likelihood))


def advance_expert(
    graph: Graph, belief: ExpertBelief, destination: int, observation: str
) -> ExpertBelief:
    """Move, then condition the expert's map belief on what it sees at the reached node."""
    reached = graph.move(belief.position, destination)
    mass = belief.map_mass
    if reached in graph.patches:
        patch = graph.patches.index(reached)
        compatible = [v if m[patch] == observation else 0.0 for m, v in zip(MAPS, mass)]
        total = sum(compatible)
        if total == 0:
            raise ImpossibleEvidence("expert observation has zero evidence")
        mass = tuple(value / total for value in compatible)
    elif observation != NO_PATCH:
        raise ValueError("an expert away from a patch sees NO_PATCH")
    return ExpertBelief(reached, mass)


def initialize_belief(
    *,
    p_red: float = 0.5,
    cue_accuracy: float = 0.8,
    expert_knows_map: bool = False,
    accuracies: tuple[float, ...] | None = None,
    accuracy_given_preference: NDArray[np.float64] | None = None,
) -> WorldBelief:
    """Uniform map prior, P(expert prefers red) = p_red, and the cue law.

    With ``accuracies`` (an inferred cue accuracy) each hypothesis's cue law uses its own
    accuracy, weighted by ``accuracy_given_preference[preference, accuracy]`` (rows sum to 1;
    uniform when omitted). Without it the one accuracy is ``cue_accuracy``.

    ``expert_knows_map`` (the ``true_belief`` control) gives every hypothesis an expert certain of
    its map; the cue factor then carries no information and is uniform.
    """
    values = (cue_accuracy,) if accuracies is None else tuple(accuracies)
    if expert_knows_map and len(values) > 1:
        raise ValueError("an expert that knows the map has no cue accuracy to infer")
    weights = (
        np.full((len(PREFERENCES), len(values)), 1.0 / len(values))
        if accuracy_given_preference is None
        else np.asarray(accuracy_given_preference, dtype=np.float64)
    )
    if len(values) == 1:
        weights = np.ones((len(PREFERENCES), 1))  # exactly 1: the masses of the base space
    masses = np.array(
        [
            (1 / len(CUE_VECTORS) if expert_knows_map else cue_probability(map_, cues, accuracy))
            * (p_red if preference == "red" else 1 - p_red)
            * weights[PREFERENCES.index(preference), values.index(accuracy)]
            / len(MAPS)
            for map_, preference, cues, accuracy in hypotheses(values)
        ]
    )
    with np.errstate(divide="ignore"):
        log_mass = np.log(masses)
    if expert_knows_map:
        experts = tuple(
            ExpertBelief(0, tuple(float(m == map_) for m in MAPS))
            for map_, _, _, _ in hypotheses(values)
        )
    else:
        experts = tuple(
            initialize_expert(cues, accuracy) for _, _, cues, accuracy in hypotheses(values)
        )
    return WorldBelief(log_mass, experts)


def condition_own_cues(belief: WorldBelief, cues: Cues, accuracy: float) -> WorldBelief:
    """Condition on the learner's own private cues about the map (right with ``accuracy``).

    The learner knows its own accuracy, so only the map factor changes; the expert's beliefs
    and the rest of the hypothesis are untouched. Cues at chance (1/3) carry no information.
    """
    likelihood = np.array(
        [math.log(cue_probability(map_, cues, accuracy)) for map_ in MAPS], dtype=np.float64
    )
    by_map = np.repeat(likelihood, len(belief.log_mass) // len(MAPS))
    joint = belief.log_mass + by_map
    total = logsumexp(joint)
    if total == -math.inf:
        raise ImpossibleEvidence("the learner's own cues have zero evidence")
    return WorldBelief(joint - total, belief.expert_beliefs, belief.learner_position, belief.step)


def condition_observation(
    graph: Graph,
    belief: WorldBelief,
    observation: Observation,
    *,
    learner_position: int,
    expert_law: ExpertLaw,
    radius: int,
    expert_present: bool,
    social_noise: float = 0.0,
) -> WorldUpdate:
    """Advance every supported hypothesis's expert one step, then condition on the observation.

    The patch observation is exact. ``social_noise`` is the matched channel's replacement
    probability (uniform over the other symbols: every node and OUT_OF_VIEW); ABSENT is exact.
    With 0 an unexplainable expert move raises ImpossibleEvidence.
    """
    experts, predicted = advance_hypotheses(
        graph, belief, learner_position, expert_law, radius, expert_present
    )
    social_values = graph.nodes + 1  # positions and OUT_OF_VIEW
    local_log = np.full(len(belief.log_mass), -np.inf)
    social_log = np.full(len(belief.log_mass), -np.inf)
    repeat = _accuracies(belief)
    for index in range(len(belief.log_mass)):
        map_ = HYPOTHESES[index // repeat][0]
        if predicted[index] is None:
            continue
        if local_label(graph, map_, learner_position) == observation.local:
            local_log[index] = 0.0
        if not expert_present:
            social_log[index] = 0.0
        elif predicted[index] == observation.social:
            social_log[index] = math.log1p(-social_noise) if social_noise else 0.0
        elif social_noise:
            social_log[index] = math.log(social_noise / (social_values - 1))
    joint = belief.log_mass + local_log + social_log
    log_evidence = logsumexp(joint)
    if log_evidence == -math.inf:
        raise ImpossibleEvidence("the learner's observation has zero evidence")
    local_only = belief.log_mass + local_log
    social_log_evidence = log_evidence - logsumexp(local_only)
    updated = WorldBelief(joint - log_evidence, experts, learner_position, belief.step + 1)
    return WorldUpdate(updated, log_evidence, social_log_evidence)


def advance_hypotheses(
    graph: Graph,
    belief: WorldBelief,
    learner_position: int,
    expert_law: ExpertLaw,
    radius: int,
    expert_present: bool,
) -> tuple[tuple[ExpertBelief, ...], tuple[int | str | None, ...]]:
    """Each supported hypothesis's next expert belief and the social observation it predicts.

    An absent expert is not simulated: every prediction is ABSENT and expert beliefs stay put.
    """
    if not expert_present:
        absent = tuple(None if m == -math.inf else ABSENT for m in belief.log_mass)
        return belief.expert_beliefs, absent
    experts: list[ExpertBelief] = []
    predicted: list[int | str | None] = []
    repeat = _accuracies(belief)
    for index, (state, log_mass) in enumerate(zip(belief.expert_beliefs, belief.log_mass)):
        map_, preference, _ = HYPOTHESES[index // repeat]
        if log_mass == -math.inf:
            experts.append(state)
            predicted.append(None)
            continue
        destination = expert_law(state, preference)
        following = advance_expert(graph, state, destination, local_label(graph, map_, destination))
        experts.append(following)
        predicted.append(
            social_observation(
                graph,
                learner_position,
                following.position,
                radius=radius,
                expert_present=expert_present,
            )
        )
    return tuple(experts), tuple(predicted)


def _shape(belief: WorldBelief) -> tuple[int, int, int]:
    """(map, preference, cues x accuracy): with one accuracy, the base space's shape."""
    return len(MAPS), len(PREFERENCES), len(CUE_VECTORS) * _accuracies(belief)


def expert_red_probability(belief: WorldBelief) -> float:
    """P(the expert prefers red): knowledge carried to the next episode."""
    mass = np.exp(belief.log_mass).reshape(_shape(belief)).sum(axis=(0, 2))
    return float(mass[0] / mass.sum())


def accuracy_given_preference(
    belief: WorldBelief, previous: NDArray[np.float64]
) -> NDArray[np.float64]:
    """P(cue accuracy | preference), rows in PREFERENCES order: knowledge carried to the next
    episode with P(red). A preference with no mass keeps its ``previous`` row."""
    joint = np.exp(belief.log_mass).reshape(len(MAPS), len(PREFERENCES), -1, _accuracies(belief))
    table = joint.sum(axis=(0, 2))
    totals = table.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        rows = np.where(totals > 0, table / totals, previous)
    return np.asarray(rows, dtype=np.float64)


def accuracy_marginal(belief: WorldBelief) -> NDArray[np.float64]:
    joint = np.exp(belief.log_mass).reshape(-1, _accuracies(belief))
    return np.asarray(joint.sum(axis=0), dtype=np.float64)


def map_marginal(belief: WorldBelief) -> NDArray[np.float64]:
    return np.exp(belief.log_mass).reshape(_shape(belief)).sum(axis=(1, 2))


def mass_on_expert_belief(belief: WorldBelief, map_mass: tuple[float, ...]) -> float:
    """Evaluator: the learner's mass on hypotheses whose expert holds the belief ``map_mass``
    (equal within 1e-12): how well it recovers what the expert actually believes."""
    target = np.asarray(map_mass)
    keep = np.array(
        [
            np.allclose(state.map_mass, target, rtol=0.0, atol=1e-12)
            for state in belief.expert_beliefs
        ]
    )
    return float(np.exp(belief.log_mass)[keep].sum())


__all__ = [
    "ABSENT",
    "HYPOTHESES",
    "PREFERENCES",
    "ExpertBelief",
    "ExpertLaw",
    "Observation",
    "WorldBelief",
    "WorldUpdate",
    "accuracy_given_preference",
    "accuracy_marginal",
    "advance_expert",
    "condition_observation",
    "condition_own_cues",
    "expert_red_probability",
    "hypotheses",
    "initialize_belief",
    "initialize_expert",
    "map_marginal",
    "mass_on_expert_belief",
]
