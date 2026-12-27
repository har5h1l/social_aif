"""Choosing: which known map to watch the expert on, then one episode beside it on a new map.

A learner that ``watches`` is offered maps it knows and sees the expert's first moves on the one it
picks: the most informative (``chosen``) or any (``random``). Only what it learns about what the
expert wants carries over. Every learner then forages the same new world beside the same expert.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from social_learning.configs import stream_rng
from social_learning.env import MAPS, RED, ForagingEnv, Layout, layouts
from social_learning.episodes import (
    draw_expert_cue,
    draw_world,
    expert_walk,
    forage,
    replay,
    watched,
)
from social_learning.expert_model import glimpse_information
from social_learning.learners import make_learner
from social_learning.runs import Tables
from social_learning.scores import episode_label, evaluator_row, forage_row, right_share
from social_learning.social import SocialLearner


def watch_maps(
    settings: Mapping[str, Any], seed: int, entry: Mapping[str, Any], tables: Tables
) -> list[SocialLearner]:
    """The learner of ``entry`` takes its glimpses, knowing each offered map. Returns it after each."""
    root, choosing = settings["run"]["root_seed"], settings["choosing"]
    steps, look = settings["run"]["steps_per_episode"], choosing["steps_per_glimpse"]
    learner = make_watcher(entry, settings)
    after = []
    for glimpse in range(1, choosing["glimpses"] + 1):
        key = f"{seed}/{glimpse}"
        offers = _offers(settings, key)
        values = np.zeros(len(offers))
        if entry["watches"] == "chosen":
            q_wants = np.exp(learner.log_wants)
            values = np.array(
                [
                    glimpse_information(learner.assumptions, q_wants, *offer, look, steps)
                    for offer in offers
                ]
            )
        ties = np.flatnonzero(values >= values.max() - 1e-12)
        picked = int(ties[int(stream_rng(root, key, "learner_ties").random() * len(ties))])
        actions = _glimpse(settings, seed, f"{key}/{picked}", offers[picked])
        seen = watched(offers[picked][1], actions, steps)
        _, learner = replay(learner.begin(offers[picked][0]), [(None, o) for o in seen])
        after.append(learner)
        tables["glimpses"].append(
            {
                "agent": entry["name"],
                "seed": seed,
                "glimpse": glimpse,
                **{f"offer_{i}": offer_number(offer) for i, offer in enumerate(offers)},
                "picked": picked,
                **{f"expert_action_{i}": action for i, action in enumerate(actions, start=1)},
            }
        )
    return after


def make_watcher(entry: Mapping[str, Any], settings: Mapping[str, Any]) -> SocialLearner:
    """The learner of ``entry`` as it takes glimpses: it is told each offered map."""
    told_the_map = {**settings, "learner": {**settings["learner"], "accuracy": 1.0}}
    learner = make_learner(entry, told_the_map)
    assert isinstance(learner, SocialLearner)
    return learner


def _offers(settings: Mapping[str, Any], key: str) -> list[tuple[Layout, int]]:
    """Different known maps, drawn evenly from every layout and every way to fill it."""
    rng = stream_rng(settings["run"]["root_seed"], key, "offers")
    numbers = rng.choice(
        len(layouts()) * len(MAPS), settings["choosing"]["maps_offered"], replace=False
    )
    return [numbered_offer(int(number)) for number in numbers]


def offer_number(offer: tuple[Layout, int]) -> int:
    """An offered layout and contents as one number, as ``glimpses.csv`` holds it."""
    return layouts().index(offer[0]) * len(MAPS) + offer[1]


def numbered_offer(number: int) -> tuple[Layout, int]:
    """The layout and contents with this offer number."""
    return layouts()[number // len(MAPS)], number % len(MAPS)


def _glimpse(
    settings: Mapping[str, Any], seed: int, key: str, offer: tuple[Layout, int]
) -> list[int]:
    """The expert's first steps on one offered map, with a new cue for that map."""
    layout, contents = offer
    drawn = draw_world(settings, seed, key)
    uniform = stream_rng(settings["run"]["root_seed"], key, "memory").random()
    expert_cue = draw_expert_cue(settings, contents, uniform)
    world = replace(drawn, layout=layout, contents=contents, expert_cue=expert_cue)
    rng = stream_rng(settings["run"]["root_seed"], key, "expert_actions")
    actions = expert_walk(settings, world, settings["run"]["steps_per_episode"], rng)
    return actions[: settings["choosing"]["steps_per_glimpse"]]


def simulate_choosing_seed(settings: Mapping[str, Any], seed: int, tables: Tables) -> None:
    """One new world and expert walk; every learner forages it, a watcher after each glimpse."""
    root, steps = settings["run"]["root_seed"], settings["run"]["steps_per_episode"]
    key = f"{seed}/test"
    world = draw_world(settings, seed, key)
    actions = expert_walk(settings, world, steps, stream_rng(root, key, "expert_actions"))
    tables["evaluator"].append(evaluator_row(world, settings, actions, {"seed": seed}))
    for entry in settings["agents"]:
        learner = make_learner(entry, settings)
        if "watches" in entry:
            assert isinstance(learner, SocialLearner)
            after = watch_maps(settings, seed, entry, tables)
            tested: list[tuple[int, Any]] = [
                (number, replace(learner, log_wants=watcher.log_wants))
                for number, watcher in enumerate(after, start=1)
            ]
        else:
            if isinstance(learner, SocialLearner) and learner.assumptions.preference == "given":
                learner = learner.told(world.expert_wants)
            tested = [(0, learner)]
        for glimpses, each in tested:
            belief = np.exp(each.log_wants) if isinstance(each, SocialLearner) else None
            env = ForagingEnv(
                world.layout, world.contents, wants=RED, cue=world.learner_cue, steps=steps
            )
            rng = stream_rng(root, key, "learner_actions")
            lived, _ = forage(env, each.begin(world.layout), actions, rng)
            want_right = true_want = None
            if belief is not None:
                want_right = right_share(belief, world.expert_wants, 1e-12)
                true_want = float(belief[world.expert_wants])
            tables["episodes"].append(
                {
                    "agent": entry["name"],
                    "seed": seed,
                    "glimpses": glimpses,
                    **episode_label(world, settings),
                    "want_right": want_right,
                    "true_want": true_want,
                    **forage_row(lived, world),
                }
            )
