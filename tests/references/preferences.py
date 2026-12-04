"""Plain-Python reference for the value of watching the expert (no project preference code)."""

from __future__ import annotations

import math


def utilities(w: float, kappa: float, red_depth: int, blue_depth: int, rho: float) -> list[float]:
    s = 1.0 / rho
    return [w - kappa * s * red_depth, (1 - w) - kappa * s * blue_depth, 0.0]


def value_of_information(
    probability: list[float],
    points: list[tuple[float, float]],
    likelihood: list[list[float]],
    red_depth: int,
    blue_depth: int,
    rho: float,
) -> float:
    """Expected best posterior value after one observation minus the best value now.

    For each observation o: p(o) = sum_g q(g) L(g, o); posterior q(g | o) = q(g) L(g, o) / p(o);
    the agent then takes the option with the highest posterior expected utility.
    """
    table = [utilities(w, k, red_depth, blue_depth, rho) for w, k in points]
    now = max(sum(q * row[a] for q, row in zip(probability, table)) for a in range(3))
    after = 0.0
    for o in range(len(likelihood[0])):
        joint = [q * likelihood[g][o] for g, q in enumerate(probability)]
        evidence = math.fsum(joint)
        if evidence == 0:
            continue
        best = max(
            math.fsum(j / evidence * row[a] for j, row in zip(joint, table)) for a in range(3)
        )
        after += evidence * best
    return after - now
