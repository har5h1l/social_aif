"""The foraging graph world shared by every realization.

A graph is a hub (node 0) with arms of given lengths; arm ``a`` holds nodes at depths 1..L_a,
numbered consecutively. ``arms=(2, 2, 2)`` is the original three-arm graph (patches 2, 4, 6).
An action names the destination node: stay, or one edge. A move to another node succeeds with
probability ``rho`` and otherwise leaves the agent in place; staying always succeeds.

World learning puts one red, one blue and one empty patch at the three arm ends (the *map*).
Preference learning puts red and blue food at chosen depths of two corridors (the *layout*).
Eating happens on arrival at food the agent can eat, and ends that agent's episode. Each agent's slips draw from its own
named stream, so the expert behaves identically in every learner's run of the same seed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import permutations, product
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Label = Literal["red", "blue", "empty"]
Preference = Literal["red", "blue"]
Map = tuple[Label, Label, Label]
Cues = tuple[Label, Label, Label]

LABELS: tuple[Label, ...] = ("red", "blue", "empty")
PREFERENCES: tuple[Preference, ...] = ("red", "blue")
MAPS: tuple[Map, ...] = tuple((v[0], v[1], v[2]) for v in permutations(LABELS))
CUE_VECTORS: tuple[Cues, ...] = tuple((v[0], v[1], v[2]) for v in product(LABELS, repeat=3))
NO_PATCH = "NO_PATCH"
OUT_OF_VIEW = "OUT_OF_VIEW"
ABSENT = "ABSENT"


@dataclass(frozen=True)
class Graph:
    """Hub-and-arms graph. Nodes: 0 is the hub; then each arm's nodes from shallow to deep."""

    arms: tuple[int, ...]

    @cached_property
    def nodes(self) -> int:
        return 1 + sum(self.arms)

    @cached_property
    def edges(self) -> tuple[tuple[int, int], ...]:
        edges = []
        start = 1
        for length in self.arms:
            previous = 0
            for node in range(start, start + length):
                edges.append((previous, node))
                previous = node
            start += length
        return tuple(edges)

    @cached_property
    def legal(self) -> NDArray[np.bool_]:
        """legal[position, destination]: stay or one edge."""
        table = np.eye(self.nodes, dtype=bool)
        for left, right in self.edges:
            table[left, right] = table[right, left] = True
        table.flags.writeable = False
        return table

    @cached_property
    def patches(self) -> tuple[int, ...]:
        """The deepest node of each arm."""
        ends, start = [], 0
        for length in self.arms:
            start += length
            ends.append(start)
        return tuple(ends)

    def node_at(self, arm: int, depth: int) -> int:
        """Node at ``depth`` (1-based) along ``arm``; depth 0 is the hub."""
        return 0 if depth == 0 else 1 + sum(self.arms[:arm]) + depth - 1

    def arm_of(self, node: int) -> int | None:
        if node == 0:
            return None
        start = 1
        for arm, length in enumerate(self.arms):
            if node < start + length:
                return arm
            start += length
        raise ValueError(f"node {node} is outside the graph")

    def depth(self, node: int) -> int:
        arm = self.arm_of(node)
        return 0 if arm is None else node - self.node_at(arm, 1) + 1

    def distance(self, left: int, right: int) -> int:
        return int(self.distances[left, right])

    @cached_property
    def distances(self) -> NDArray[np.int64]:
        depth = np.array([self.depth(node) for node in range(self.nodes)])
        arm = [self.arm_of(node) for node in range(self.nodes)]
        table = np.zeros((self.nodes, self.nodes), dtype=np.int64)
        for a in range(self.nodes):
            for b in range(self.nodes):
                same = arm[a] is not None and arm[a] == arm[b]
                table[a, b] = abs(depth[a] - depth[b]) if same else depth[a] + depth[b]
        table.flags.writeable = False
        return table

    def toward(self, position: int, target: int) -> int:
        """The neighbour of ``position`` one edge closer to ``target`` (``position`` if equal)."""
        if position == target:
            return position
        options = np.flatnonzero(self.legal[position])
        return int(min(options, key=lambda node: (self.distances[node, target], node)))

    def move(self, position: int, destination: int) -> int:
        if not self.legal[position, destination]:
            raise ValueError(f"move {position}->{destination} must stay or traverse one edge")
        return destination


@lru_cache(maxsize=None)
def graph(arms: tuple[int, ...]) -> Graph:
    return Graph(tuple(arms))


def cue_probability(map_: Map, cues: Cues, accuracy: float = 0.8) -> float:
    """P(cues | map): each cue is right with ``accuracy`` and otherwise one of the other two."""
    wrong = round((1.0 - accuracy) / 2.0, 15)
    return math.prod(accuracy if actual == cue else wrong for actual, cue in zip(map_, cues))


def draw_map(rng: np.random.Generator) -> Map:
    return MAPS[int(rng.integers(len(MAPS)))]


def draw_cues(map_: Map, rng: np.random.Generator, accuracy: float = 0.8) -> Cues:
    wrong = round((1.0 - accuracy) / 2.0, 15)
    cues = [
        LABELS[int(rng.choice(3, p=[accuracy if label == actual else wrong for label in LABELS]))]
        for actual in map_
    ]
    return (cues[0], cues[1], cues[2])


def local_label(graph_: Graph, map_: Map, node: int) -> str:
    """What an agent standing at ``node`` sees under ``map_`` (world learning)."""
    return map_[graph_.patches.index(node)] if node in graph_.patches else NO_PATCH


def social_observation(
    graph_: Graph, learner: int, expert: int, *, radius: int, expert_present: bool
) -> int | str:
    """The expert's position if present and within ``radius`` edges, else OUT_OF_VIEW / ABSENT."""
    if not expert_present:
        return ABSENT
    return expert if graph_.distance(learner, expert) <= radius else OUT_OF_VIEW


def social_channel(
    symbol: int | str, graph_: Graph, noise: float, rng: np.random.Generator
) -> int | str:
    """The matched social channel: keep the raw symbol with probability 1 - noise, else draw
    uniformly from the other symbols of the alphabet (every node and OUT_OF_VIEW). ABSENT is exact.

    Two draws are taken every call, so paired learners stay aligned on the episode's stream.
    """
    flip, pick = float(rng.random()), int(rng.integers(graph_.nodes))
    if symbol == ABSENT or flip >= noise:
        return symbol
    others = [s for s in (*range(graph_.nodes), OUT_OF_VIEW) if s != symbol]
    return others[pick]  # type: ignore[no-any-return]


@dataclass
class ForagingWorld:
    """One episode's objective world: positions, food, slips and who has eaten.

    ``food`` maps nodes to labels. ``learner_eats`` / ``expert_eats`` name the labels each agent
    eats on arrival (eating ends that agent's episode). Truth lives here and in the evaluator,
    never in an agent's inputs.
    """

    graph: Graph
    food: Mapping[int, str]
    learner_eats: tuple[str, ...]
    expert_eats: tuple[str, ...]
    learner_rng: np.random.Generator
    expert_rng: np.random.Generator
    learner_rho: float = 1.0
    expert_rho: float = 1.0
    learner: int = 0
    expert: int = 0
    learner_ate: str | None = None
    expert_ate: str | None = None
    learner_moves: int = 0

    def _attempt(
        self, position: int, destination: int, rho: float, rng: np.random.Generator
    ) -> int:
        self.graph.move(position, destination)
        if destination == position or rho >= 1.0 or rng.random() < rho:
            return destination
        return position

    def step_learner(self, destination: int) -> int:
        if self.learner_ate is not None:
            raise ValueError("the learner has already eaten this episode")
        self.learner_moves += int(destination != self.learner)
        self.learner = self._attempt(self.learner, destination, self.learner_rho, self.learner_rng)
        if self.food.get(self.learner) in self.learner_eats:
            self.learner_ate = self.food[self.learner]
        return self.learner

    def step_expert(self, destination: int) -> int:
        if self.expert_ate is not None:
            return self.expert
        self.expert = self._attempt(self.expert, destination, self.expert_rho, self.expert_rng)
        if self.food.get(self.expert) in self.expert_eats:
            self.expert_ate = self.food[self.expert]
        return self.expert
