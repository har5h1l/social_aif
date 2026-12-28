"""The numbers of a run with a limited view of the expert (``configs/variants/``).

The derived tables of the paper assume that the learner sees every move of the expert, so these runs
have their own short summary: how often each learner finds its food, what social curiosity changes,
and how the learner behaves towards the expert (how often it sees its move, how often it watches,
how far from it it stays).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from social_learning.analysis.stats import Estimate, intervals, paired, per_run
from social_learning.env import MANHATTAN, WATCH
from social_learning.runs import load

CURIOUS, NOT_CURIOUS, ALONE = "full", "no_social_curiosity", "solitary"

EPISODE_MEASURES = ("survived", "steps", "true_want_end", "true_map_end")
EARLY = 2
"""Survival is also given for the first ``EARLY`` episodes, before the preference is learned."""
STEP_MEASURES = ("expert_seen", "watches", "distance")
"""Per step, averaged within each episode: the expert's move was seen, the learner watched, and
the Manhattan distance between the two after the step."""


def per_episode(folder: str | Path) -> pd.DataFrame:
    """One row per agent and episode, with the measures of both tables."""
    episodes, steps = load(folder, "episodes"), load(folder, "steps")
    steps = steps.assign(
        watches=(steps["action"] == WATCH).astype(float),
        distance=MANHATTAN[steps["cell"].astype(int), steps["expert_cell"].astype(int)],
    )
    keys = ["agent", "seed", "episode"]
    behaviour = steps.groupby(keys)[list(STEP_MEASURES)].mean().reset_index()
    return episodes.merge(behaviour, on=keys, validate="one_to_one")


def summary(folder: str | Path) -> pd.DataFrame:
    """Each agent's mean of each measure, its difference from the solitary learner, and the full
    learner minus the learner without social curiosity, each with a 95% interval over seeds."""
    rows = per_episode(folder)
    early = rows[rows["episode"] <= EARLY].rename(columns={"survived": f"survived_1_{EARLY}"})
    return pd.concat(
        [
            _summary(rows, (*EPISODE_MEASURES, *STEP_MEASURES)),
            _summary(early, (f"survived_1_{EARLY}",)),
        ],
        ignore_index=True,
    )


def _summary(rows: pd.DataFrame, measures: tuple[str, ...]) -> pd.DataFrame:
    by_agent = {agent: table for agent, table in rows.groupby("agent")}
    out = []
    for measure in measures:
        for agent, table in by_agent.items():
            if table[measure].isna().any():
                continue
            out.append(_row(measure, agent, "mean", per_run(table, measure)))
            if agent != ALONE and ALONE in by_agent and measure.startswith("survived"):
                gain = paired(table, by_agent[ALONE], measure)
                out.append(_row(measure, agent, f"minus {ALONE}", gain))
        if {CURIOUS, NOT_CURIOUS} <= set(by_agent):
            curious, other = by_agent[CURIOUS], by_agent[NOT_CURIOUS]
            if not (curious[measure].isna().any() or other[measure].isna().any()):
                effect = paired(curious, other, measure)
                out.append(_row(measure, CURIOUS, f"minus {NOT_CURIOUS}", effect))
    return pd.DataFrame(out)


def _row(measure: str, agent: str, what: str, values: pd.Series) -> dict[str, object]:
    estimate: Estimate = intervals(values.to_numpy(dtype=float)[:, None])[0]
    return {
        "measure": measure,
        "agent": agent,
        "what": what,
        "estimate": estimate.estimate,
        "lower": estimate.lower,
        "upper": estimate.upper,
        "runs": estimate.runs,
    }


def same_choices(folder: str | Path) -> float:
    """Share of episodes in which the full learner and the one without social curiosity take
    exactly the same actions."""
    steps = load(folder, "steps")
    walks = steps.groupby(["seed", "episode", "agent"])["action"].apply(tuple).unstack()
    return float(np.mean(walks[CURIOUS] == walks[NOT_CURIOUS]))
