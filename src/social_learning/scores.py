"""Beliefs scored against the truth, and the rows of the tables."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from social_learning.env import (
    BLUE,
    EAT,
    MAPS,
    NO_PATCH,
    RED,
    START,
    World,
    destination,
)
from social_learning.episodes import Step, expert_kind, world_layouts
from social_learning.model import Floats
from social_learning.social import SocialBelief

Row = dict[str, Any]


# ---- Scoring beliefs against the truth ----


def belief_scores(belief: Any, world: World, when: str) -> Row:
    """What a belief says about the truth of the episode. Empty where a learner has no such belief."""
    maps = belief.maps
    red_where_blue_is = MAPS[:, list(MAPS[world.contents]).index(BLUE)] == RED
    scores = {
        "true_map": maps[world.contents],
        "log_true_map": np.log(maps[world.contents]),
        "red_at_blue": maps[red_where_blue_is].sum(),
        "true_want": None,
        "true_cue": None,
        "cue_right": None,
    }
    if hasattr(belief, "wants"):
        scores["true_want"] = belief.wants[world.expert_wants]
    if isinstance(belief, SocialBelief):
        if world.expert_cue is not None:
            scores["true_cue"] = belief.expert_cues[world.expert_cue]
        scores["cue_right"] = belief.cue_right
    return {f"{name}_{when}": _plain(value) for name, value in scores.items()}


def before_first_check(steps: list[Step]) -> tuple[Step, bool]:
    """The last step before the learner first sees a patch, and whether it ever does.

    Without a check this is the last step of the episode.
    """
    for previous, step in zip(steps, steps[1:]):
        if step.observation.patch != NO_PATCH:
            return previous, True
    return steps[-1], False


def log_score(steps: Iterable[Step]) -> float | None:
    """Log probability a learner gave, in turn, to everything it saw. None if it explains nobody."""
    beliefs = [step.belief for step in steps]
    if not isinstance(beliefs[-1], SocialBelief):
        return None
    return float(sum(belief.expert_score + belief.patch_score for belief in beliefs[1:]))


def right_share(probability: Floats, truth: int, tolerance: float) -> float:
    """1 if the most probable option is the true one, 1/n if it is one of n equal ones, else 0."""
    best = probability >= probability.max() - tolerance
    return float(best[truth] / best.sum())


def _plain(value: Any) -> float | None:
    return None if value is None else float(value)


# ---- Rows ----


def step_rows(
    steps: list[Step], label: Row, expert_actions: list[int] | None = None
) -> list[Row]:
    """Whole numbers only: together with the config they are enough to replay the episode.

    With a limited view, pass the expert's actions: the rows then give where the expert truly is and
    whether the learner saw its move (``expert_seen``), not only what was seen.
    """
    rows, expert_cell = [], START
    for number, step in enumerate(steps[1:], start=1):
        seen = step.observation
        action = seen.expert_action if expert_actions is None else expert_actions[number - 1]
        if action is not None:
            expert_cell = destination(expert_cell, action)
        row = {
            **label,
            "step": number,
            "action": step.action,
            "cell": seen.cell,
            "patch": seen.patch,
            "expert_cell": None if action is None else expert_cell,
            "expert_ate": None if action is None else int(action == EAT),
        }
        if expert_actions is not None:
            row["expert_seen"] = int(seen.expert_action is not None)
        rows.append(row)
    return rows


def episode_label(world: World, settings: Mapping[str, Any]) -> Row:
    available = world_layouts(settings)
    return {"layout": available.index(world.layout), "cue": world.learner_cue}


def expert_outcome(world: World, actions: Iterable[int]) -> tuple[int, int | None]:
    """Did the expert eat its food in time, and the index of the first patch it reached (or None)."""
    cell, survived, first = START, 0, None
    for action in actions:
        if action == EAT:
            survived |= int(_holds(world, cell) == world.expert_wants)
        cell = destination(cell, action)
        if first is None and cell in world.layout:
            first = world.layout.index(cell)
    return survived, first


def evaluator_row(
    world: World, settings: Mapping[str, Any], actions: Iterable[int], label: Row
) -> Row:
    survived, first = expert_outcome(world, actions)
    return {
        **label,
        "contents": world.contents,
        "expert_cue": world.expert_cue,
        "expert_wants": world.expert_wants,
        "expert_horizon": (
            settings["expert"]["horizon"] if expert_kind(settings) == "forager" else None
        ),
        "expert_survived": survived,
        "expert_first_patch": first,
    }


def forage_row(steps: list[Step], world: World) -> Row:
    last = steps[-1].observation
    before, checked = before_first_check(steps)
    return {
        "survived": int(last.finished),
        "steps": len(steps) - 1,
        "checked": int(checked),
        **belief_scores(before.belief, world, "before"),
        **belief_scores(steps[-1].belief, world, "end"),
        "log_score": log_score(steps),
    }


def watch_row(steps: list[Step], learner: Any, world: World) -> Row:
    """How well the learner predicted each action until the expert had eaten, and read its wants."""
    right: list[float] = []
    scores: list[float] = []
    for before, step in zip(steps, steps[1:]):
        action = step.observation.expert_action
        assert action is not None
        guesses = np.atleast_2d(learner.predict_expert(before.belief))
        right.append(float(np.mean([right_share(guess, action, 1e-9) for guess in guesses])))
        if isinstance(step.belief, SocialBelief):
            scores.append(step.belief.expert_score)
        cell = before.belief.expert_cell
        if action == EAT and _holds(world, cell) == world.expert_wants:
            break
    wants = steps[-1].belief.wants
    return {
        "moves_right": float(np.mean(right)),
        "moves_log_score": float(np.mean(scores)) if scores else None,
        "want_right": right_share(wants, world.expert_wants, 1e-12),
        "true_want": float(wants[world.expert_wants]),
    }


def _holds(world: World, cell: int) -> int:
    return int(MAPS[world.contents, world.layout.index(cell)])
