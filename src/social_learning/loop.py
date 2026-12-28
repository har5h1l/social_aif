"""Watching and foraging runs, and running a config."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from social_learning.choosing import simulate_choosing_seed
from social_learning.configs import load_config, stream_rng
from social_learning.env import RED, ForagingEnv
from social_learning.episodes import draw_world, expert_walk, forage, replay, watched
from social_learning.learners import learner_view, make_learner
from social_learning.runs import Tables, results_folder, run_blocks
from social_learning.scores import (
    episode_label,
    evaluator_row,
    forage_row,
    step_rows,
    watch_row,
)


def simulate_seed(settings: Mapping[str, Any], seed: int, tables: Tables) -> None:
    """Watching and foraging: every learner beside the same expert, episode after episode."""
    run, root = settings["run"], settings["run"]["root_seed"]
    total = run["steps_per_episode"]
    learners = {entry["name"]: make_learner(entry, settings) for entry in settings["agents"]}
    view = learner_view(settings)
    for episode in range(1, run["episodes_per_run"] + 1):
        key = f"{seed}/{episode}"
        world = draw_world(settings, seed, key)
        rng = stream_rng(root, key, "expert_actions")
        actions = expert_walk(settings, world, total, rng)
        when = {"seed": seed, "episode": episode}
        tables["evaluator"].append(evaluator_row(world, settings, actions, when))
        for name, learner in learners.items():
            learner = learner.begin(world.layout)
            if settings["episode"] == "watching":
                seen = [(None, seen) for seen in watched(world.learner_cue, actions, total)]
                steps, learners[name] = replay(learner, seen)
                outcome = watch_row(steps, learner, world)
            else:
                env = ForagingEnv(
                    world.layout,
                    world.contents,
                    wants=RED,
                    cue=world.learner_cue,
                    steps=total,
                    view=view,
                )
                rng = stream_rng(root, key, "learner_actions")
                steps, learners[name] = forage(env, learner, actions, rng)
                outcome = forage_row(steps, world)
            label = {"agent": name, **when}
            tables["steps"] += step_rows(steps, label, actions if view.limited else None)
            tables["episodes"].append({**label, **episode_label(world, settings), **outcome})


def simulate(settings: Mapping[str, Any], seeds: range) -> Tables:
    """Every table of one block of seeds."""
    choosing = settings["episode"] == "choosing"
    tables: Tables = {"episodes": [], "evaluator": [], "glimpses" if choosing else "steps": []}
    for seed in seeds:
        (simulate_choosing_seed if choosing else simulate_seed)(settings, seed, tables)
    return tables


def run_config(
    config: str | Path, *, scale: str, output_root: str | Path | None = None, workers: int = 1
) -> Path:
    """Run one config at one scale, or finish a run that was interrupted. Returns its folder."""
    settings = load_config(config, scale)
    folder = results_folder(settings, output_root)
    run_blocks(folder, settings, simulate, workers=workers)
    return folder
