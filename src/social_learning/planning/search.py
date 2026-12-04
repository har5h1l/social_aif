"""Sophisticated-inference search with a declared rule for future choices (project-owned extension of pymdp).

Follows the search of inferactively-pymdp 1.0.4 (MIT licence, ``pymdp/planning/si.py``,
``si_policy_search``): a decision node expands every allowed action; each action has an immediate
value (negative expected free energy of that step) and observation branches with their
probabilities and posterior beliefs; an action's value is its immediate value plus the
probability-weighted value of its observation branches, and the search is complete (no pruning).

pymdp values each future decision node with a softmax average of its action values (softmax
continuation, precision gamma). This planner instead uses the best-action rule: it takes the
best action (max value, min EFE) at future choices, so ``precision=None`` gives the exact
finite-horizon Bellman values Q_h(b, a) = r(b, a) + E_o[V_{h-1}(b^{a,o})], V_h(b) = max_a Q_h(b, a).
Passing a precision reproduces pymdp's native average, the softmax comparator.

pymdp preallocates a fixed array tree and scans it once per added node; with the matched
observation noise the learner's tree has about 4e5 nodes at horizon 6, so this module recurses
depth-first instead and reuses the value of a node whose key (belief, position, clock) repeats.
That reuse is exact: equal keys have equal futures.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from typing import NamedTuple, TypeVar

import numpy as np
from numpy.typing import NDArray

Node = TypeVar("Node")


class Expansion(NamedTuple):
    """One allowed action at a decision node."""

    action: int
    value: float
    branches: Sequence[tuple[float, object]]  # (probability, child node); empty at the last step


Expand = Callable[[Node, bool], Sequence[Expansion]]


def backup(values: NDArray[np.float64], precision: float | None) -> float:
    """Value of a decision node: the best action value (max), or pymdp's softmax average (softmax comparator)."""
    if precision is None:
        return float(values.max())
    weights = np.exp(precision * (values - values.max()))
    return float(weights @ values / weights.sum())


def action_values(
    root: Node,
    horizon: int,
    actions: int,
    expand: Expand[Node],
    key: Callable[[Node], Hashable],
    *,
    precision: float | None = None,
    shorter: bool = False,
) -> NDArray[np.float64]:
    """Root action values over ``actions`` (``-inf`` where not allowed).

    ``expand(node, children)`` lists the node's allowed actions; observation branches are needed
    only when ``children`` is true. A node with no allowed action is worth zero (an ended
    episode). With ``shorter`` the result has one row per horizon ``horizon, horizon - 1, ..., 1``
    for ``lexicographic_best`` to break ties; shorter trees are smaller, so this adds a fraction.
    """
    memo: dict[tuple[Hashable, int], float] = {}

    def q_values(node: Node, remaining: int) -> list[tuple[int, float]]:
        out = []
        for action, value, branches in expand(node, remaining > 1):
            continuation = sum(p * node_value(child, remaining - 1) for p, child in branches)
            out.append((action, value + continuation))
        return out

    def node_value(node: object, remaining: int) -> float:
        index = (key(node), remaining)  # type: ignore[arg-type]
        if index not in memo:
            values = q_values(node, remaining)  # type: ignore[arg-type]
            memo[index] = backup(np.array([v for _, v in values]), precision) if values else 0.0
        return memo[index]

    rows = range(horizon, 0, -1) if shorter else (horizon,)
    result = np.full((len(rows), actions), -np.inf)
    for row, remaining in enumerate(rows):
        for action, value in q_values(root, remaining):
            result[row, action] = value
    return result if shorter else result[0]


def lexicographic_best(values: NDArray[np.float64], tolerance: float) -> NDArray[np.int64]:
    """Actions tied at the full horizon (row 0), narrowed by each shorter horizon in turn.

    Among actions of equal value over the horizon this keeps those that are also best sooner:
    the same total, reached earlier. It refines ties only; it never changes a value.
    """
    candidates = np.flatnonzero(np.isfinite(values[0]))
    for row in values:
        best = row[candidates].max()
        candidates = candidates[row[candidates] >= best - tolerance * max(1.0, abs(best))]
    return candidates
