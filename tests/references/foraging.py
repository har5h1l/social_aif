"""Independent plain-Python references for the foraging planners (no project planning code).

The graph is rebuilt here from arm lengths. Recursions enumerate every action and every raw
observation symbol, and value decision nodes with the maximum (best action) or a softmax average (the
native pymdp softmax comparator, pruning disabled).
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict

import numpy as np

MAPS = list(itertools.permutations(("red", "blue", "empty")))
PREFERENCES = ("red", "blue")
CUES = list(itertools.product(("red", "blue", "empty"), repeat=3))
HYPOTHESES = [(m, p, c) for m in MAPS for p in PREFERENCES for c in CUES]


def adjacency(arms):
    """Neighbours including self; nodes numbered hub 0 then each arm shallow to deep."""
    neighbours = defaultdict(set)
    node, patches = 1, []
    for length in arms:
        previous = 0
        for _ in range(length):
            neighbours[previous].add(node)
            neighbours[node].add(previous)
            previous = node
            node += 1
        patches.append(previous)
    for n in range(node):
        neighbours[n].add(n)
    return {n: tuple(sorted(v)) for n, v in neighbours.items()}, tuple(patches), node


def distance(neighbours, a, b):
    frontier, seen, steps = {a}, {a}, 0
    while b not in frontier:
        frontier = {m for n in frontier for m in neighbours[n] if m not in seen}
        seen |= frontier
        steps += 1
    return steps


def label(patches, map_, node):
    return map_[patches.index(node)] if node in patches else "NO_PATCH"


def backup_value(values, precision):
    """Decision-node value: the maximum (precision None, best action) or the softmax-weighted average."""
    legal = np.isfinite(values)
    if precision is None:
        return float(values[legal].max())
    weights = np.exp(precision * (values[legal] - values[legal].max()))
    return float(weights @ values[legal] / weights.sum())


def expert(arms, position, map_mass, preference, horizon, precision=None, cost=0.03, info=0.1):
    neighbours, patches, nodes = adjacency(arms)

    def recurse(position, mass, remaining):
        values = np.full(nodes, -np.inf)
        for d in neighbours[position]:
            groups = defaultdict(float)
            for m, w in zip(MAPS, mass):
                groups[label(patches, m, d)] += w
            groups = {k: v for k, v in groups.items() if v > 0}
            value = groups.get(preference, 0.0) - cost * (d != position)
            value -= info * sum(p * math.log(p) for p in groups.values())
            if remaining > 1:
                for observed, p in groups.items():
                    posterior = np.array(
                        [w if label(patches, m, d) == observed else 0 for m, w in zip(MAPS, mass)]
                    )
                    value += p * backup_value(recurse(d, posterior / p, remaining - 1), precision)
            values[d] = value
        return values

    return recurse(position, np.array(map_mass), horizon)


def entropy(weights, key):
    marginal = defaultdict(float)
    for hypothesis, w in weights.items():
        marginal[key(hypothesis)] += w
    return -sum(w * math.log(w) for w in marginal.values() if w > 0)


def learner(
    arms,
    mass,
    positions,
    states,
    start,
    *,
    horizon,
    alpha,
    beta,
    reward,
    cost=0.02,
    precision=None,
    radius=0,
    present_steps=0,
    noise=0.0,
    target="joint",
):
    """``mass``: {hypothesis index: probability}; ``positions[h][t]`` / ``states[h][t]``: the
    forecast expert node / private state. Every raw social symbol is its own branch (no merging).
    """
    neighbours, patches, nodes = adjacency(arms)
    symbols = list(range(nodes)) + ["OUT_OF_VIEW"]
    by_map = lambda i: HYPOTHESES[i][0]  # noqa: E731
    by_map_pref = lambda i: HYPOTHESES[i][:2]  # noqa: E731

    def events(i, node, step):
        """{(local, social): probability} for hypothesis i at forecast step ``step``."""
        local = label(patches, HYPOTHESES[i][0], node)
        if step > present_steps:
            return {(local, "ABSENT"): 1.0}
        e = positions[i][step]
        raw = e if distance(neighbours, node, e) <= radius else "OUT_OF_VIEW"
        out = {}
        for s in symbols:
            p = 1 - noise if s == raw else noise / (len(symbols) - 1)
            if p > 0:
                out[(local, s)] = p
        return out

    def recurse(position, weights, step):
        values = np.full(nodes, -np.inf)
        by_target = lambda i: HYPOTHESES[i][:2] + (states[i][step],)  # noqa: E731
        key = by_map_pref if target == "preference" else by_target
        prior_map, prior_target = entropy(weights, by_map), entropy(weights, key)
        for d in neighbours[position]:
            branches = defaultdict(dict)
            for i, w in weights.items():
                for observation, p in events(i, d, step + 1).items():
                    branches[observation][i] = w * p
            expected_map = expected_target = continuation = red = 0.0
            for (local, _), members in branches.items():
                p = sum(members.values())
                posterior = {i: w / p for i, w in members.items()}
                expected_map += p * entropy(posterior, by_map)
                expected_target += p * entropy(posterior, key)
                red += p * (local == "red")
                if step + 1 < horizon and local != "red":  # eating red ends the episode
                    continuation += p * backup_value(recurse(d, posterior, step + 1), precision)
            world_gain = prior_map - expected_map
            expert_gain = prior_target - prior_map - expected_target + expected_map
            immediate = (
                reward * red + alpha * world_gain + beta * expert_gain - cost * (d != position)
            )
            values[d] = immediate + continuation
        return values

    return recurse(start, mass, 0)
