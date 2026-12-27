"""What can be worked out after a run, by replaying saved episodes and glimpses.

A learner can be passed through the saved actions and observations of any run, its own or another's,
because ``steps.csv`` and ``episodes.csv`` hold everything it saw. Only scoring needs
``evaluator.csv``. The tables made this way are saved in ``<folder>/derived/``.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from social_learning.analysis.rules import Explained, knows_rule
from social_learning.choosing import make_watcher, numbered_offer
from social_learning.configs import load_settings, stream_rng
from social_learning.env import (
    BLUE,
    CAN_MOVE,
    DISTANCE,
    EAT,
    MAPS,
    MOVE_TO,
    NO_CUE,
    NO_PATCH,
    RED,
    START,
    Layout,
    Observation,
    World,
    toward,
)
from social_learning.episodes import (
    Step,
    draw_world,
    expert_kind,
    expert_walk,
    replay,
    watched,
    world_layouts,
)
from social_learning.expert_model import glimpse_information_parts
from social_learning.learners import make_learner
from social_learning.maths import condition, log
from social_learning.runs import (
    check_code,
    load,
    read_manifest,
    run_jobs,
)
from social_learning.scores import (
    before_first_check,
    belief_scores,
    evaluator_row,
    log_score,
)
from social_learning.social import SocialBelief, SocialLearner

Floats = NDArray[np.float64]
Row = dict[str, Any]
Settings = Mapping[str, Any]
Frames = dict[str, pd.DataFrame]

SAME_RECORDS = (
    "full",
    "true_belief",
    "egocentric",
    "egocentric_true_belief",
    "mind_only",
    "reaction",
)
"""The learners compared on the records of *full*. Those a config lacks are left out."""

SHORT_LOOK_AHEAD = 3
EXPLANATIONS = ("same_as_me", "plans_3", "smells_food", "ignores_food")
"""What a learner that weighs explanations holds possible: a forager like itself, one that looks
``SHORT_LOOK_AHEAD`` steps ahead, and the two rules."""


# ---- Replaying saved episodes ----


def saved_steps(
    settings: Settings, episode: Row, steps: Sequence[Row]
) -> list[tuple[int | None, Observation]]:
    """The (action, observation) pairs of one saved episode, the first without an action.

    ``episode`` is its row of ``episodes.csv``, ``steps`` its rows of ``steps.csv`` in order.
    """
    total = settings["run"]["steps_per_episode"]
    pairs: list[tuple[int | None, Observation]] = [
        (None, Observation(START, NO_PATCH, total, cue=int(episode["cue"])))
    ]
    expert_cell = START
    for number, row in enumerate(steps, start=1):
        action = None if pd.isna(row["action"]) else int(row["action"])
        patch = int(row["patch"])
        expert_action = None
        if not pd.isna(row["expert_cell"]):
            moved_to = int(row["expert_cell"])
            expert_action = _expert_action(expert_cell, moved_to, int(row["expert_ate"]))
            expert_cell = moved_to
        observation = Observation(
            cell=int(row["cell"]),
            patch=patch,
            steps_left=total - number,
            cue=NO_CUE,
            expert_action=expert_action,
            finished=number == len(steps) and episode.get("survived") == 1,
        )
        pairs.append((action, observation))
    return pairs


def _expert_action(before: int, after: int, ate: int) -> int:
    """The one possible action that leads between two cells. Blocked moves are never taken."""
    if ate:
        return EAT
    return int(np.flatnonzero(CAN_MOVE[before] & (MOVE_TO[before] == after))[0])


def replay_episodes(
    learner: Any, settings: Settings, episodes: pd.DataFrame, steps: pd.DataFrame
) -> Iterator[tuple[Row, Any, list[Step]]]:
    """Pass one saved run (one learner's rows, one seed) through a learner, episode after episode.

    Yields each episode's row, the learner as it began that episode, and what it believed.
    """
    rows = {number: frame.to_dict("records") for number, frame in steps.groupby("episode")}
    layout_list = world_layouts(settings)
    for episode in episodes.sort_values("episode").to_dict("records"):
        begun = learner.begin(layout_list[int(episode["layout"])])
        pairs = saved_steps(settings, episode, rows[episode["episode"]])
        lived, learner = replay(begun, pairs)
        yield episode, begun, lived


def _entry(settings: Settings, name: str) -> Row:
    for entry in settings["agents"]:
        if entry["name"] == name:
            return dict(entry)
    raise ValueError(f"the config has no learner named {name!r}")


def _world(settings: Settings, episode: Row, truth: Row) -> World:
    """The truth of a saved episode, for scoring only."""
    layout_list = world_layouts(settings)
    return World(
        layout=layout_list[int(episode["layout"])],
        contents=int(truth["contents"]),
        expert_cue=None if pd.isna(truth["expert_cue"]) else int(truth["expert_cue"]),
        expert_wants=int(truth["expert_wants"]),
        learner_cue=int(episode["cue"]),
    )


# ---- The derived tables of foraging ----


def same_records(folder: str | Path, *, workers: int = 1) -> Path:
    """What the learners of ``SAME_RECORDS`` conclude from the episodes *full* lived.

    One row per learner, seed and episode: beliefs just before the first patch check and at the
    end, and the log score of the expert's moves seen before that check. Each learner carries its
    own beliefs from episode to episode. Saved as ``derived/same_records.csv``.
    """
    check_code(folder)
    settings = load_settings(folder)
    names = [entry["name"] for entry in settings["agents"] if entry["name"] in SAME_RECORDS]
    if "full" not in names:
        raise ValueError("the config has no learner named 'full'")
    frames = {table: load(folder, table) for table in ("episodes", "steps", "evaluator")}
    for table in ("episodes", "steps"):
        frames[table] = frames[table][frames[table]["agent"] == "full"]
    job = partial(_same_records_seeds, settings, names)
    return _save(folder, "same_records", _by_seed(job, frames, workers))


def _same_records_seeds(settings: Settings, names: list[str], frames: Frames) -> list[Row]:
    truths = {(row["seed"], row["episode"]): row for row in frames["evaluator"].to_dict("records")}
    rows = []
    for seed, episodes in frames["episodes"].groupby("seed"):
        steps = frames["steps"][frames["steps"]["seed"] == seed]
        for name in names:
            learner = make_learner(_entry(settings, name), settings)
            for episode, _, lived in replay_episodes(learner, settings, episodes, steps):
                world = _world(settings, episode, truths[seed, episode["episode"]])
                label = {"agent": name, "seed": seed, "episode": episode["episode"]}
                rows.append({**label, **_beliefs(lived, world)})
    return rows


def _beliefs(lived: list[Step], world: World) -> Row:
    before, checked = before_first_check(lived)
    seen = lived[: next(i for i, step in enumerate(lived) if step is before) + 1]
    return {
        "checked": int(checked),
        **belief_scores(before.belief, world, "before"),
        **belief_scores(lived[-1].belief, world, "end"),
        "expert_score_before": _expert_score(seen),
    }


def _expert_score(steps: list[Step]) -> float | None:
    """Summed log probability of the expert's moves. None for a learner that explains nobody."""
    if not isinstance(steps[-1].belief, SocialBelief):
        return None
    return float(sum(step.belief.expert_score for step in steps[1:]))


def noticeable(folder: str | Path, truth_name: str, *, workers: int = 1) -> Path:
    """How well the learner with the right assumptions predicts what each explaining learner saw.

    ``truth_name`` is the config's learner whose assumptions are right. One row per explaining
    learner, seed and episode: its own log score and ``right_log_score``, the right learner's on
    the same records. Saved as ``derived/noticeable.csv``.
    """
    check_code(folder)
    settings = load_settings(folder)
    if settings["episode"] != "foraging" or expert_kind(settings) != "forager":
        raise ValueError("noticeable is defined for foraging runs beside a forager expert")
    _entry(settings, truth_name)
    frames = {table: load(folder, table) for table in ("episodes", "steps")}
    job = partial(_noticeable_seeds, settings, truth_name)
    return _save(folder, "noticeable", _by_seed(job, frames, workers))


def _noticeable_seeds(settings: Settings, truth_name: str, frames: Frames) -> list[Row]:
    names = [entry["name"] for entry in settings["agents"] if entry["kind"] == "explains"]
    rows = []
    for (seed, name), episodes in frames["episodes"].groupby(["seed", "agent"]):
        if name not in names:
            continue
        steps = frames["steps"]
        steps = steps[(steps["seed"] == seed) & (steps["agent"] == name)]
        if name == truth_name:  # replaying its own run only gives back the saved score
            saved = episodes.sort_values("episode").to_dict("records")
            scored = [(episode, episode["log_score"]) for episode in saved]
        else:
            right = make_learner(_entry(settings, truth_name), settings)
            replayed = replay_episodes(right, settings, episodes, steps)
            scored = [(episode, log_score(lived)) for episode, _, lived in replayed]
        for episode, right_score in scored:
            label = {"agent": name, "seed": seed, "episode": episode["episode"]}
            scores = {"log_score": episode["log_score"], "right_log_score": right_score}
            rows.append({**label, **scores})
    return rows


def surprise(folder: str | Path, *, workers: int = 1) -> Path:
    """How surprised a learner that only watches is, and what that teaches it about the map.

    It stays at the start, checks nothing and sees the expert's whole walk. One row per learner,
    seed and episode: the summed log probability (nats) of the first 3 moves and of all of them,
    and log2 of its belief in the true map above chance, after 3 moves and at the end. The learners
    are those that explain with beliefs of their own and, beside an expert that follows a rule,
    ``knows_rule``. ``wants`` says whether each starts not knowing what the expert wants
    (``unknown``) or is ``told``; one that takes it to want what it wants itself keeps to that.
    Watching alone never tells what the expert wants, so nothing carries over between episodes.
    The walks are drawn again as the run drew them. Saved as ``derived/surprise.csv``.
    """
    check_code(folder)
    settings = load_settings(folder)
    if settings["episode"] != "foraging":
        raise ValueError("surprise is defined for foraging runs")
    frames = {"evaluator": load(folder, "evaluator")}
    job = partial(_surprise_seeds, settings)
    return _save(folder, "surprise", _by_seed(job, frames, workers))


def _surprise_seeds(settings: Settings, frames: Frames) -> list[Row]:
    steps = settings["run"]["steps_per_episode"]
    kind, accuracy = expert_kind(settings), settings["expert"]["accuracy"]
    learners = {  # the others believe what *full* believes; they only plan differently
        entry["name"]: make_learner(entry, settings)
        for entry in settings["agents"]
        if entry["kind"] == "explains"
        and entry.get("foresee_expert", True)
        and entry.get("social_curiosity", True)
    }
    rows = []
    for truth in frames["evaluator"].to_dict("records"):
        seed, episode = int(truth["seed"]), int(truth["episode"])
        world, actions = _redraw(settings, truth)
        seen = [(None, o) for o in watched(world.learner_cue, actions, steps)]
        for wants, belief in (
            ("unknown", np.full(2, 0.5)),
            ("told", np.eye(2)[world.expert_wants]),
        ):
            explained = {}
            for name, learner in learners.items():
                assert isinstance(learner, SocialLearner)
                if wants == "told" and learner.assumptions.preference != "equal":
                    learner = learner.told(world.expert_wants)
                explained[name] = _explain(learner.begin(world.layout), seen)
            if kind != "forager":
                explained["knows_rule"] = knows_rule(
                    kind, world.layout, accuracy, log(belief), actions
                )
            for name, (scores, maps) in explained.items():
                label = {"agent": name, "seed": seed, "episode": episode, "wants": wants}
                rows.append({**label, **_surprise_row(scores, maps, world.contents)})
    return rows


def _redraw(settings: Settings, truth: Row) -> tuple[World, list[int]]:
    """The world of an episode and the expert's walk, which must be the one the run saw."""
    key = f"{int(truth['seed'])}/{int(truth['episode'])}"
    root, steps = settings["run"]["root_seed"], settings["run"]["steps_per_episode"]
    world = draw_world(settings, int(truth["seed"]), key)
    actions = expert_walk(settings, world, steps, stream_rng(root, key, "expert_actions"))
    for column, value in evaluator_row(world, settings, actions, {}).items():
        if (None if pd.isna(truth[column]) else truth[column]) != value:
            raise ValueError(f"{key}: the redrawn {column} disagrees with evaluator.csv")
    return world, actions


def _explain(learner: SocialLearner, seen: list[tuple[None, Observation]]) -> Explained:
    """The log probability of each of the expert's moves, and the belief about the map after it."""
    lived, _ = replay(learner, seen)
    beliefs = [step.belief for step in lived[1:]]
    return [belief.expert_score for belief in beliefs], [belief.maps for belief in beliefs]


def _surprise_row(scores: list[float], maps: list[Floats], contents: int) -> Row:
    bits = [_bits(belief, contents) for belief in maps]
    return {
        "moves_log_score_3": float(sum(scores[:3])),
        "moves_log_score_end": float(sum(scores)),
        "map_bits_3": bits[2],
        "map_bits_end": bits[-1],
    }


def explanations(folder: str | Path, *, workers: int = 1) -> Path:
    """Whether a learner that only watches can notice how the expert is built.

    It watches as in ``surprise``, told what the expert wants, and weighs ``EXPLANATIONS`` by how
    well each predicts the moves, every one with the learner's unexplained share. It starts each
    seed with equal belief in all and carries that belief from episode to episode. One row per
    seed and episode: ``belief_<explanation>`` at the end of the episode, and ``map_bits_3``, as in
    ``surprise``, of its belief about the map averaged over the explanations. Saved as
    ``derived/explanations.csv``.
    """
    check_code(folder)
    settings = load_settings(folder)
    if settings["episode"] != "foraging":
        raise ValueError("explanations is defined for foraging runs")
    frames = {"evaluator": load(folder, "evaluator")}
    job = partial(_explanation_seeds, settings)
    return _save(folder, "explanations", _by_seed(job, frames, workers))


def _explanation_seeds(settings: Settings, frames: Frames) -> list[Row]:
    steps, share = settings["run"]["steps_per_episode"], settings["learner"]["unexplained"]
    entry = _entry(settings, "full")
    same = make_learner(entry, settings)
    short = make_learner({**entry, "expert_horizon": SHORT_LOOK_AHEAD}, settings)
    assert isinstance(same, SocialLearner) and isinstance(short, SocialLearner)
    rows = []
    for seed, truths in frames["evaluator"].groupby("seed"):
        log_weights = np.full(len(EXPLANATIONS), -np.log(len(EXPLANATIONS)))
        for truth in truths.sort_values("episode").to_dict("records"):
            world, actions = _redraw(settings, truth)
            seen = [(None, o) for o in watched(world.learner_cue, actions, steps)]
            wants = log(np.eye(2)[world.expert_wants])
            explained = [
                _explain(learner.told(world.expert_wants).begin(world.layout), seen)
                for learner in (same, short)
            ] + [
                knows_rule(kind, world.layout, 1.0, wants, actions, share)
                for kind in EXPLANATIONS[2:]
            ]
            scores = np.array([moves for moves, _ in explained])
            after_3, _ = condition(log_weights, scores[:, :3].sum(axis=1))
            log_weights, _ = condition(log_weights, scores.sum(axis=1))
            maps = np.exp(after_3) @ np.array([beliefs[2] for _, beliefs in explained])
            belief = {f"belief_{n}": p for n, p in zip(EXPLANATIONS, np.exp(log_weights))}
            label = {"seed": seed, "episode": int(truth["episode"])}
            rows.append({**label, **belief, "map_bits_3": _bits(maps, world.contents)})
    return rows


def _bits(maps: Floats, contents: int) -> float:
    """log2 of the belief in the true map above chance."""
    return float(np.log2(maps[contents] * len(MAPS)))


def _by_seed(job: Callable[[Frames], list[Row]], frames: Frames, workers: int) -> list[Row]:
    """Run a job on blocks of seeds, in spawned workers when asked. Rows stay in seed order."""
    seeds = np.unique(np.concatenate([frame["seed"].to_numpy() for frame in frames.values()]))
    blocks = np.array_split(seeds, max(1, len(seeds) // 50))  # small tables keep lookups fast
    parts = [
        {name: frame[frame["seed"].isin(block)] for name, frame in frames.items()}
        for block in blocks
    ]
    return [row for rows in run_jobs(job, parts, workers) for row in rows]


def _save(folder: str | Path, name: str, rows: list[Row]) -> Path:
    """Write ``derived/<name>.csv``, the run's fingerprint first. It appears only when complete."""
    target = Path(folder) / "derived" / f"{name}.csv"
    target.parent.mkdir(exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.insert(0, "fingerprint", read_manifest(Path(folder))["fingerprint"])
    temporary = target.with_name(f".{target.name}.tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, target)
    return target


def load_derived(folder: str | Path, name: str) -> pd.DataFrame:
    """One derived table. Raises if it was made from other data than the folder now holds."""
    path = Path(folder) / "derived" / f"{name}.csv"
    frame = pd.read_csv(path)
    manifest = read_manifest(Path(folder))
    same_code = set(frame["fingerprint"]) == {manifest["fingerprint"]}
    if not same_code or set(frame["seed"]) != set(range(manifest["seeds_merged"])):
        raise ValueError(f"{path} is out of date; build it again")
    return frame


# ---- The derived table of choosing ----


def situations(folder: str | Path, *, workers: int = 1) -> Path:
    """Every map each watcher was offered: what tells it apart and what a glimpse would tell.

    One row per watcher, seed, glimpse and offer. ``picked`` marks the map watched.
    ``food_distance`` is the steps between the red and the blue patch; ``different_directions`` is
    1 if no first move from the start lies on a shortest path to both. ``wants_information`` is
    I(w;o|x) and ``cue_information`` I(m;o|x,w), in nats, under the watcher's belief before that
    glimpse, which replaying the earlier glimpses gives. Saved as ``derived/situations.csv``.
    """
    check_code(folder)
    settings = load_settings(folder)
    frames = {"glimpses": load(folder, "glimpses")}
    job = partial(_situation_seeds, settings)
    return _save(folder, "situations", _by_seed(job, frames, workers))


def _situation_seeds(settings: Settings, frames: Frames) -> list[Row]:
    choosing = settings["choosing"]
    steps, look = settings["run"]["steps_per_episode"], choosing["steps_per_glimpse"]
    rows = []
    for (seed, name), glimpses in frames["glimpses"].groupby(["seed", "agent"]):
        learner = make_watcher(_entry(settings, name), settings)
        for record in glimpses.sort_values("glimpse").to_dict("records"):
            offers = [
                numbered_offer(int(record[f"offer_{i}"])) for i in range(choosing["maps_offered"])
            ]
            picked = int(record["picked"])
            for number, (layout, contents) in enumerate(offers):
                wants, cue = glimpse_information_parts(
                    learner.assumptions, np.exp(learner.log_wants), layout, contents, look, steps
                )
                rows.append(
                    {
                        "agent": name,
                        "seed": seed,
                        "glimpse": record["glimpse"],
                        "offer": number,
                        "picked": int(number == picked),
                        **_foods(layout, contents),
                        "wants_information": wants,
                        "cue_information": cue,
                    }
                )
            layout, contents = offers[picked]
            actions = [int(record[f"expert_action_{i}"]) for i in range(1, look + 1)]
            seen = watched(contents, actions, steps)
            _, learner = replay(learner.begin(layout), [(None, o) for o in seen])
    return rows


def _foods(layout: Layout, contents: int) -> Row:
    """Where the two foods of a map are, as seen from the start."""
    red, blue = (layout[list(MAPS[contents]).index(food)] for food in (RED, BLUE))
    shared = toward(START, red) & toward(START, blue)
    return {
        "food_distance": int(DISTANCE[red, blue]),
        "different_directions": int(not shared.any()),
    }


# ---- One run, step by step ----


def show(folder: str | Path, agent: str, seed: int) -> str:
    """A table of one learner's run with its beliefs and action values at every step.

    ``values`` are those of the choice made from the row's belief (the next row's action), in the
    order up, left, stay, right, down, eat.
    """
    check_code(folder)
    settings = load_settings(folder)
    if settings["episode"] == "choosing":
        raise ValueError("choosing saves glimpses, not steps, so it has no step-by-step view")
    episodes, steps = load(folder, "episodes"), load(folder, "steps")
    episodes = episodes[(episodes["agent"] == agent) & (episodes["seed"] == seed)]
    steps = steps[(steps["agent"] == agent) & (steps["seed"] == seed)]
    if episodes.empty:
        raise ValueError(f"{folder} has no run of {agent!r} with seed {seed}")
    learner = make_learner(_entry(settings, agent), settings)
    foraging = settings["episode"] == "foraging"
    header = "ep step act cell patch expert | maps 0-5 | red  cue_right | values"
    lines = [header]
    for episode, begun, lived in replay_episodes(learner, settings, episodes, steps):
        rows = steps[steps["episode"] == episode["episode"]].to_dict("records")
        for number, step in enumerate(lived):
            values = None
            if foraging and number < len(lived) - 1:
                values = begun.infer_policies(step.belief)[1]
            row = rows[number - 1] if number else None
            lines.append(_line(int(episode["episode"]), number, step, row, values))
    return "\n".join(lines)


def _line(episode: int, number: int, step: Step, row: Row | None, values: Floats | None) -> str:
    seen, belief = step.observation, step.belief
    expert = START if row is None else row["expert_cell"]
    action = "-" if step.action is None else str(step.action)
    patch = "-" if seen.patch == NO_PATCH else str(seen.patch)
    maps = getattr(belief, "maps", None)
    wants = getattr(belief, "wants", None)
    cells = [
        f"{episode:2d} {number:4d} {action:>3} {seen.cell:4d} {patch:>5}",
        f" {'-' if pd.isna(expert) else int(expert):>6} |",
        " - |" if maps is None else " " + " ".join(f"{p:.2f}" for p in maps) + " |",
        "   -" if wants is None else f" {wants[RED]:.2f}",
        f" {belief.cue_right:.2f}" if isinstance(belief, SocialBelief) else "    -",
        " |" if values is None else " | " + " ".join(f"{v:7.3f}" for v in values),
    ]
    return "".join(cells)
