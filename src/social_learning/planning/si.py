"""Sophisticated-inference planners for world learning (any hub-and-arms graph).

Both planners use the search in ``planning/search.py``: at future choices the planner takes the best
action (max value) unless a softmax comparator precision is passed.

* **Expert.** Its state is its position and private map belief. It values standing on its
  preferred colour (1 per step), pays ``move_cost`` per move and values ``information_weight`` x
  the entropy of the label it will see. It never eats. Ties go to the lowest node index; that is
  part of the expert law every learner assumes.
* **Learner.** Its belief is the joint law over (map, expert preference, expert private state).
  Value of a step = ``reward`` x P(reaching red) - ``move_cost`` x moved + alpha I(W; Y)
  + beta I(X_E; Y | W), with Y the step's observation (patch label and the expert's position
  under the social channel). Eating red ends the episode, so nothing after it is valued.

**Expert target.** ``target="joint"`` scores X_E = (expert preference, expert private state at
the forecast step). Y depends on a hypothesis only through (map, preference, current expert
state), so I(W; Y) + I(X_E; Y | W) equals the information about the whole hypothesis.
``target="preference"`` scores the preference alone (the ablation). Information is recomputed
from the imagined posterior at every forecast step.

**Social channel.** When the expert is present the raw symbol is its position if within
``radius`` edges of the learner, else OUT_OF_VIEW. With probability ``noise`` it is replaced by a
uniform draw from the other symbols of the alphabet (every node and OUT_OF_VIEW). When absent the
symbol is ABSENT, exactly. The planner's tree is exact under this law: symbols whose likelihood is
the same for every hypothesis (unpredicted symbols, or one predicted by all) leave the belief
unchanged, so they are merged into one branch; merging a sufficient statistic changes no
probability, posterior or information value.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from social_learning.control import TIE_TOLERANCE, select_action, tied_best
from social_learning.envs.foraging import (
    LABELS,
    MAPS,
    NO_PATCH,
    PREFERENCES,
    Graph,
    Preference,
    local_label,
)
from social_learning.models.world import (
    HYPOTHESES,
    ExpertBelief,
    ExpertLaw,
    WorldBelief,
    advance_expert,
)
from social_learning.planning.search import Expansion, action_values, lexicographic_best

LOCALS = (*LABELS, NO_PATCH)
_HYPOTHESIS_MAP = np.array([MAPS.index(m) for m, _, _ in HYPOTHESES])
_HYPOTHESIS_PREFERENCE = np.array([PREFERENCES.index(p) for _, p, _ in HYPOTHESES])


# ---- Expert ----


def expert_values(
    graph: Graph,
    state: ExpertBelief,
    *,
    preference: Preference,
    horizon: int,
    move_cost: float = 0.03,
    information_weight: float = 0.1,
    precision: float | None = None,
) -> NDArray[np.float64]:
    """Root action values of the expert over all nodes (``-inf`` where not allowed)."""
    patches = graph.patches

    def expand(node: tuple[int, tuple[float, ...]], children: bool) -> list[Expansion]:
        position, mass = node
        out = []
        for destination in map(int, np.flatnonzero(graph.legal[position])):
            groups: dict[str, list[float]] = {}
            for map_, weight in zip(MAPS, mass):
                label = map_[patches.index(destination)] if destination in patches else NO_PATCH
                groups.setdefault(label, [0.0] * len(MAPS))[MAPS.index(map_)] = weight
            probability = {label: sum(w) for label, w in groups.items() if sum(w) > 0}
            value = (
                probability.get(preference, 0.0)
                - move_cost * (destination != position)
                - information_weight * sum(p * math.log(p) for p in probability.values())
            )
            branches = (
                [
                    (p, (destination, tuple(w / p for w in groups[label])))
                    for label, p in probability.items()
                ]
                if children
                else []
            )
            out.append(Expansion(destination, value, branches))
        return out

    return action_values(
        (state.position, state.map_mass),
        horizon,
        graph.nodes,
        expand,
        key=lambda node: node,
        precision=precision,
    )


@lru_cache(maxsize=400_000)
def expert_destination(
    graph: Graph,
    state: ExpertBelief,
    preference: Preference,
    horizon: int,
    move_cost: float = 0.03,
    information_weight: float = 0.1,
) -> int:
    """The expert law: a pure, memoized function of its private state (lowest-index ties)."""
    values = expert_values(
        graph,
        state,
        preference=preference,
        horizon=horizon,
        move_cost=move_cost,
        information_weight=information_weight,
    )
    return int(tied_best(values)[0])


def expert_law(graph: Graph, horizon: int, **costs: float) -> ExpertLaw:
    def law(state: ExpertBelief, preference: Preference) -> int:
        return expert_destination(graph, state, preference, horizon, **costs)

    return law


# ---- Learner ----


@dataclass(frozen=True)
class LearnerDecision:
    """Chosen destination, root action values and the root step's parts per destination.

    Information parts are raw nats (unweighted); NaN marks destinations that are not allowed.
    ``expert_information`` is the declared target's; the joint target splits into
    ``preference_information`` + ``expert_state_information``.
    """

    destination: int
    action_value: NDArray[np.float64]
    reward: NDArray[np.float64]
    movement: NDArray[np.float64]
    world_information: NDArray[np.float64]
    expert_information: NDArray[np.float64]
    preference_information: NDArray[np.float64]
    expert_state_information: NDArray[np.float64]


@dataclass(frozen=True)
class _Classes:
    """Distinct supported hypotheses (map, preference, expert state) and their masses."""

    map_index: NDArray[np.int64]
    preference_index: NDArray[np.int64]
    states: tuple[ExpertBelief, ...]
    mass: NDArray[np.float64]


def _classes(belief: WorldBelief) -> _Classes:
    """Hypotheses grouped by what the observations depend on: (map, preference, expert state).

    The expert's cues and cue accuracy matter only through its state, so hypotheses that differ
    only there and agree on the state are one class.
    """
    groups: dict[tuple[int, int, ExpertBelief], float] = {}
    repeat = len(belief.log_mass) // len(HYPOTHESES)  # cue-accuracy values
    for index in np.flatnonzero(np.isfinite(belief.log_mass)):
        key = (
            int(_HYPOTHESIS_MAP[index // repeat]),
            int(_HYPOTHESIS_PREFERENCE[index // repeat]),
            belief.expert_beliefs[index],
        )
        groups[key] = groups.get(key, 0.0) + math.exp(float(belief.log_mass[index]))
    keys = list(groups)
    mass = np.array([groups[k] for k in keys])
    return _Classes(
        np.array([k[0] for k in keys]),
        np.array([k[1] for k in keys]),
        tuple(k[2] for k in keys),
        mass / mass.sum(),
    )


def forecast_expert(
    graph: Graph, classes: _Classes, *, steps: int, expert_law: ExpertLaw
) -> NDArray[np.int64]:
    """Expert position under each class for forecast steps 0..steps (shape (C, steps + 1))."""
    positions = np.zeros((len(classes.states), steps + 1), dtype=np.int64)
    for c, state in enumerate(classes.states):
        map_ = MAPS[classes.map_index[c]]
        preference = PREFERENCES[classes.preference_index[c]]
        positions[c, 0] = state.position
        for step in range(1, steps + 1):
            destination = expert_law(state, preference)
            state = advance_expert(graph, state, destination, local_label(graph, map_, destination))
            positions[c, step] = state.position
    return positions


@dataclass(frozen=True)
class _Table:
    """Observation rows of every allowed destination from one position at one forecast step.

    Rows of destination i are ``starts[i]:starts[i + 1]``; ``likelihood[r, c]`` = P(row r | class c).
    """

    destinations: NDArray[np.int64]
    starts: NDArray[np.int64]
    likelihood: NDArray[np.float64]
    row_destination: NDArray[np.int64]
    eats: NDArray[np.bool_]
    unchanged: NDArray[np.bool_]
    conditional_entropy: NDArray[np.float64]  # (destinations, C): H(Y | class)
    red: NDArray[np.float64]  # (destinations, C): 1 if red is at the destination
    moved: NDArray[np.float64]


def _social_rows(
    social: NDArray[np.int64], symbols: int, noise: float
) -> list[tuple[NDArray[np.float64], bool]]:
    """Social likelihood rows over classes (merged where uninformative) and an unchanged flag."""
    predicted = np.unique(social)
    if noise == 0.0:
        return [((social == s).astype(np.float64), bool(np.all(social == s))) for s in predicted]
    other = noise / (symbols - 1)
    rows: list[tuple[NDArray[np.float64], bool]] = []
    constant = (symbols - len(predicted)) * other
    for s in predicted:
        match = social == s
        if match.all():
            constant += 1.0 - noise
        else:
            rows.append((np.where(match, 1.0 - noise, other), False))
    if constant > 0:
        rows.append((np.full(len(social), constant), True))
    return rows


def _table(
    graph: Graph,
    classes: _Classes,
    positions: NDArray[np.int64],
    step: int,
    position: int,
    *,
    radius: int,
    present: bool,
    noise: float,
) -> _Table:
    destinations = np.flatnonzero(graph.legal[position])
    n = graph.nodes
    blocks, row_destination, eats, unchanged, entropy, red = [], [], [], [], [], []
    starts = [0]
    for i, destination in enumerate(destinations):
        labels = np.array(
            [LOCALS.index(local_label(graph, MAPS[m], int(destination))) for m in classes.map_index]
        )
        social = (
            np.where(
                graph.distances[destination, positions[:, step]] <= radius, positions[:, step], n
            )
            if present
            else np.zeros(len(labels), dtype=np.int64)
        )
        social_rows = _social_rows(social, n + 1, noise if present else 0.0)
        for label in np.unique(labels):
            in_label = labels == label
            for row, same in social_rows:
                values = np.where(in_label, row, 0.0)
                if values.any():
                    blocks.append(values)
                    row_destination.append(i)
                    eats.append(LOCALS[label] == "red")
                    unchanged.append(same and bool(in_label.all()))
        starts.append(len(blocks))
        rows = np.array(blocks[starts[-2] :])
        with np.errstate(divide="ignore", invalid="ignore"):
            entropy.append(-np.sum(np.where(rows > 0, rows * np.log(rows), 0.0), axis=0))
        red.append((labels == LOCALS.index("red")).astype(np.float64))
    return _Table(
        destinations,
        np.array(starts),
        np.array(blocks),
        np.array(row_destination),
        np.array(eats),
        np.array(unchanged),
        np.array(entropy),
        np.array(red),
        (destinations != position).astype(np.float64),
    )


def _entropy_rows(probability: NDArray[np.float64]) -> NDArray[np.float64]:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(probability > 0, -probability * np.log(probability), 0.0)


def _terms(
    table: _Table, mass: NDArray[np.float64], groups: tuple[NDArray[np.float64], ...]
) -> tuple[NDArray[np.float64], ...]:
    """Joint rows and per-destination predictive, world, preference and joint information.

    ``groups`` are one-hot class -> map and class -> (map, preference) matrices.
    """
    joint = table.likelihood * mass
    predictive = joint.sum(axis=1)
    starts = table.starts[:-1]
    observation_entropy = np.add.reduceat(_entropy_rows(predictive), starts)
    information = []
    for group in groups:
        prior = float(_entropy_rows(mass @ group).sum())
        together = np.add.reduceat(_entropy_rows(joint @ group).sum(axis=1), starts)
        information.append(observation_entropy + prior - together)
    total = observation_entropy - table.conditional_entropy @ mass
    return joint, predictive, information[0], information[1] - information[0], total


def plan_learner(
    graph: Graph,
    belief: WorldBelief,
    *,
    horizon: int,
    expert_law: ExpertLaw,
    tie_rng: np.random.Generator,
    alpha: float = 1.0,
    beta: float = 1.0,
    reward: float = 1.0,
    move_cost: float = 0.02,
    radius: int = 1,
    expert_steps: int = 0,
    noise: float = 0.0,
    target: str = "joint",
    precision: float | None = None,
) -> LearnerDecision:
    """Sophisticated-inference decision over the learner's joint belief.

    The action maximizes the horizon value; ties are narrowed by shorter horizons (the same value
    sooner, ``lexicographic_best``) and any remaining tie is drawn from the tie stream.

    ``expert_steps`` is how many of the coming steps the expert is present for (0 when absent;
    an expert-leaves episode counts down to 0). ``precision`` selects the softmax comparator.
    """
    if target not in ("joint", "preference"):
        raise ValueError(f"unknown expert information target: {target}")
    classes = _classes(belief)
    present_steps = min(horizon, expert_steps)
    positions = forecast_expert(graph, classes, steps=present_steps, expert_law=expert_law)
    by_map = np.eye(len(MAPS))[classes.map_index]
    by_preference = np.eye(len(MAPS) * len(PREFERENCES))[
        classes.map_index * len(PREFERENCES) + classes.preference_index
    ]
    groups = (by_map, by_preference)
    tables: dict[tuple[int, int], _Table] = {}

    def table(step: int, position: int) -> _Table:
        if (step, position) not in tables:
            tables[step, position] = _table(
                graph,
                classes,
                positions,
                step,
                position,
                radius=radius,
                present=step <= present_steps,
                noise=noise,
            )
        return tables[step, position]

    def expert_part(world: Any, preference: Any, total: Any) -> Any:
        return total - world if target == "joint" else preference

    def expand(node: tuple[int, int, bool, NDArray[np.float64]], children: bool) -> list[Expansion]:
        position, step, ate, mass = node
        if ate:
            return []
        t = table(step + 1, position)
        joint, predictive, world, preference, total = _terms(t, mass, groups)
        values = (
            reward * (t.red @ mass)
            - move_cost * t.moved
            + alpha * world
            + beta * expert_part(world, preference, total)
        )
        branches: list[list[tuple[float, object]]] = [[] for _ in t.destinations]
        if children:
            for r in np.flatnonzero(predictive > 0):
                child = mass if t.unchanged[r] else joint[r] / predictive[r]
                destination = int(t.destinations[t.row_destination[r]])
                branches[t.row_destination[r]].append(
                    (float(predictive[r]), (destination, step + 1, bool(t.eats[r]), child))
                )
        return [Expansion(int(d), float(v), b) for d, v, b in zip(t.destinations, values, branches)]

    def key(node: tuple[int, int, bool, NDArray[np.float64]]) -> tuple[int, int, bool, bytes]:
        position, step, ate, mass = node
        return position, step, ate, hashlib.blake2b(mass.tobytes(), digest_size=16).digest()

    root = (belief.learner_position, 0, False, classes.mass)
    table_of_values = action_values(
        root, horizon, graph.nodes, expand, key, precision=precision, shorter=True
    )
    values = table_of_values[0]
    candidates = lexicographic_best(table_of_values, TIE_TOLERANCE)
    tied = np.where(np.isin(np.arange(graph.nodes), candidates), 0.0, -np.inf)
    t = table(1, belief.learner_position)
    _, _, world, preference, total = _terms(t, classes.mass, groups)

    def full(part: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.full(graph.nodes, np.nan)
        out[t.destinations] = part
        return out

    return LearnerDecision(
        select_action(tied, tie_rng),
        values,
        full(reward * (t.red @ classes.mass)),
        full(move_cost * t.moved),
        full(world),
        full(expert_part(world, preference, total)),
        full(preference),
        full(total - world - preference),
    )


__all__ = [
    "LearnerDecision",
    "expert_destination",
    "expert_law",
    "expert_values",
    "forecast_expert",
    "plan_learner",
]
