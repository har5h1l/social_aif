"""Probes of finished world-learning runs: replays that change one thing and play on.

* **Retained versus reset (E7).** After 10, 20 and 40 trained episodes, 5 evaluation episodes
  (fresh map and cues on dedicated streams ``seed:evalJ``, the run's own expert, present all
  episode) are played twice: with the learner's kept P(expert prefers red) and with it reset to
  0.5. No learning carries between evaluation episodes.
* **Forced first action (E5).** Chosen expert-present episodes of the trained run are replayed
  on their own streams (same map, cues, own cues, expert, slips, channel noise and ties) from the
  knowledge the learner held when the episode began. The first action is forced, once to wait
  at the hub and once to the best move (the highest-valued move other than waiting; tied moves
  drawn from the episode's ``first_move`` stream); every later step is the learner's own. The
  arm that matches the learner's actual first action reproduces the saved episode.

* **Hedging.** Sampled in-arm waits of a trained learner (blue-expert episodes, the expert
  present, steps 5 and 6 by default) are re-planned from the belief the learner held then, once
  with the loop's own look-ahead and once with a look-ahead that covers the rest of the episode.
  The belief is rebuilt with the learner's own calls: the knowledge it started the episode
  with, then every earlier step's saved position and observations. At the loop's look-ahead the
  rebuilt root values must equal the saved ``action_values``; the largest difference is recorded.
  The sample is drawn per (step, expert's initial belief true or false) cell from the named stream
  ``hedging:<agent>:step<k>:false<0|1>`` (channel ``sample``).
* **Horizon.** The learner's step-1 decision in late expert-present episodes is re-planned at
  several look-aheads (default: the loop's and the whole episode) and weight pairs (default: the
  agent's own and alpha = beta = 0). States are the quantiles of the kept P(expert prefers red)
  within each expert goal; states with the same P(expert prefers red) give the same values and are
  planned once.

Each probe writes ``<folder>/probes/<probe>/`` with its own config hash and source fingerprint; its
``probe`` settings name the trained folder and that folder's fingerprint. Knowledge at the start
of an episode is read from the saved episodes table (P(expert prefers red) after the previous
episode), so a probe needs no saved beliefs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from social_learning.control import select_action
from social_learning.learners import INFERS_PREFERENCE, EfeParts
from social_learning.loop import (
    RunTask,
    expert_of,
    start_world_learner,
    world_episode,
    world_settings,
)
from social_learning.runs import (
    Results,
    RunOutput,
    finished_runs,
    open_results,
    read_run,
    read_table,
    run_all,
    stream_rng,
)

PROBES = ("retained", "first_action", "hedging", "horizon")
RETAINED_AGENTS = ("preference_inferred", "true_belief")
RETAINED_CHECKPOINTS = (10, 20, 40)  # episodes trained
RETAINED_EPISODES = 5  # evaluation episodes per checkpoint and arm
FIRST_ACTION_EPISODES = (*range(0, 10), *range(30, 40))  # early and late windows
FIRST_ACTION_ARMS = ("wait", "move")
HEDGING_STEPS = (5, 6)  # steps whose in-arm waits are re-planned
HEDGING_PER_CELL = 20  # sampled waits per (step, expert's initial belief)
HORIZON_QUANTILES = (0.1, 0.5, 0.9)  # of the kept P(expert prefers red) within an expert goal
HORIZON_LATE = 10  # first episode index counted as late
HORIZON_GOALS = ("red", "blue")


def _knowledge_before(folder: str | Path, agents: Sequence[str]) -> dict[str, dict[int, float]]:
    """{run: {episode: P(expert prefers red) when that episode began}} from the saved table.

    Episode 0 is absent: the learner starts from its own prior.
    """
    kept: dict[str, dict[int, float]] = defaultdict(dict)
    for row in read_table(folder, "episodes"):
        if row["agent"] in agents:
            kept[row["run_id"]][int(row["episode"]) + 1] = float(row["p_expert_red"])
    return kept


def _open_probe(
    folder: str | Path,
    probe: str,
    agents: Sequence[str],
    settings: Mapping[str, Any],
    runs: Collection[str] | None = None,
) -> tuple[dict[str, Any], Results, list[RunTask]]:
    """The probe's config, its results folder and one task per trained run of ``agents``
    (only the runs in ``runs`` when given)."""
    manifest = Results(Path(folder)).manifest
    if manifest["realization"] != "world_learning":
        raise ValueError("probes are defined for world learning only")
    names = {str(agent["name"]): agent for agent in manifest["settings"]["agents"]}
    missing = [agent for agent in agents if agent not in names]
    if missing:
        raise ValueError(f"{folder} has no agents {missing}")
    trained = [
        run
        for run in finished_runs(folder)
        if run.rsplit("-seed", 1)[0] in agents and (runs is None or run in runs)
    ]
    config: dict[str, Any] = {
        **manifest["settings"],
        "config_name": f"{manifest['config']}-{probe}",
        "scale_name": manifest["scales"][-1],
        "probe": {
            "kind": probe,
            "agents": list(agents),
            **settings,
            "trained_folder": Path(folder).name,
            "trained_sha256": manifest["source_sha256"],
        },
    }
    config["run"] = {**config["run"], "runs": len({run.rsplit("-seed", 1)[1] for run in trained})}
    run_tasks = [
        RunTask(names[run.rsplit("-seed", 1)[0]], int(run.rsplit("-seed", 1)[1])) for run in trained
    ]
    results = open_results(
        Path(folder) / "probes" / probe,
        config,
        [task.run_id for task in run_tasks],
    )
    return config, results, run_tasks


# ---- Retained versus reset (E7) ----


def simulate_retained_run(
    config: Mapping[str, Any], kept: Mapping[int, float], task: RunTask
) -> RunOutput:
    """Evaluation episodes for one trained run: kept knowledge versus knowledge reset to 0.5.

    ``kept`` maps each checkpoint (episodes trained) to the run's saved P(expert prefers red)
    after that episode.
    """
    root, seed = int(config["run"]["root_seed"]), task.seed
    expert = expert_of(root, seed, config)
    learner = start_world_learner(config, task.agent, expert)
    steps, episodes, evaluator = [], [], []
    for checkpoint, p_red in sorted(kept.items()):
        for arm, start in (("retained", p_red), ("reset", 0.5)):
            for index in range(int(config["probe"]["episodes"])):
                learner.p_red = start
                ids = {
                    "run_id": task.run_id,
                    "agent": task.agent["name"],
                    "seed": seed,
                    "checkpoint": checkpoint,
                    "arm": arm,
                    "start_p_expert_red": start,
                    "episode": index,
                }
                rows, row, truth = world_episode(
                    config, learner, expert, "present", f"seed{seed}:eval{index}", ids
                )
                steps.extend(rows)
                episodes.append(row)
                evaluator.extend(truth)
    return RunOutput({"steps": steps, "episodes": episodes, "evaluator": evaluator}, None)


def run_retained(
    folder: str | Path,
    *,
    checkpoints: tuple[int, ...] = RETAINED_CHECKPOINTS,
    workers: int = 1,
) -> Path:
    """Run (or resume) the retained-versus-reset probe for a finished folder."""
    config, results, run_tasks = _open_probe(
        folder,
        "retained",
        RETAINED_AGENTS,
        {"checkpoints": list(checkpoints), "episodes": RETAINED_EPISODES},
    )
    if not checkpoints or max(checkpoints) > int(config["run"]["episodes_per_run"]):
        raise ValueError("a checkpoint lies beyond the trained lifetime")
    before = _knowledge_before(folder, RETAINED_AGENTS)
    kept = {task.run_id: {c: before[task.run_id][c] for c in checkpoints} for task in run_tasks}
    run_all(
        results,
        run_tasks,
        _RetainedTask(config, kept),
        run_id=lambda task: task.run_id,
        workers=workers,
    )
    return Path(results.path)


@dataclass(frozen=True)
class _RetainedTask:
    """Picklable simulate function for ``run_all``: each run with its own kept knowledge."""

    config: Mapping[str, Any]
    kept: Mapping[str, Mapping[int, float]]

    def __call__(self, task: RunTask) -> RunOutput:
        return simulate_retained_run(self.config, self.kept[task.run_id], task)


# ---- Forced first action (E5) ----


class FirstActionForced:
    """A world learner whose first action is forced; it plans as usual (drawing the same ties)
    and acts on its own from step 2. ``arm``: "wait" (stay at the hub) or "move" (the best move
    other than waiting)."""

    def __init__(self, learner: Any, arm: str, move_rng: np.random.Generator) -> None:
        if arm not in FIRST_ACTION_ARMS:
            raise ValueError(f"unknown first-action arm {arm!r}")
        self.learner, self.arm, self.move_rng = learner, arm, move_rng
        self.own_cue_accuracy = learner.own_cue_accuracy

    def receive_own_cues(self, cues: Any) -> None:
        self.learner.receive_own_cues(cues)

    def start_episode(self, *, expert_steps: int, tie_rng: np.random.Generator) -> None:
        self.learner.start_episode(expert_steps=expert_steps, tie_rng=tie_rng)

    def decide(self, step: int) -> tuple[int, EfeParts]:
        planned, parts = self.learner.decide(step)
        if step != 1:
            return planned, parts
        values = np.array([-np.inf if v is None else v for v in parts["action_values"]])
        if self.arm == "wait":
            forced = 0  # the hub: every episode starts there
        else:
            values[0] = -np.inf
            forced = select_action(values, self.move_rng)
        return forced, {**parts, "planned_action": planned, "forced_action": forced}

    def observe(self, step: int, position: int, local: str, social: int | str) -> Any:
        return self.learner.observe(step, position, local, social)

    def summary(self) -> dict[str, Any]:
        return dict(self.learner.summary())


def simulate_first_action_run(
    config: Mapping[str, Any],
    knowledge: Mapping[int, float],
    actual: Mapping[int, int],
    task: RunTask,
) -> RunOutput:
    """Both arms of every chosen expert-present episode of one trained run.

    ``knowledge``: {episode: P(expert prefers red) when it began}; ``actual``: {episode: the
    learner's saved first action}.
    """
    root, seed = int(config["run"]["root_seed"]), task.seed
    expert = expert_of(root, seed, config)
    learner = start_world_learner(config, task.agent, expert)
    prior = learner.p_red
    steps, episodes, evaluator = [], [], []
    for episode in sorted(actual):
        key = f"seed{seed}:episode{episode}"
        for arm in FIRST_ACTION_ARMS:
            learner.p_red = knowledge.get(episode, prior)
            forced = FirstActionForced(learner, arm, stream_rng(root, key, "first_move"))
            ids = {
                "run_id": task.run_id,
                "agent": task.agent["name"],
                "seed": seed,
                "episode": episode,
                "arm": arm,
                "actual_first_action": actual[episode],
            }
            rows, row, truth = world_episode(config, forced, expert, "present", key, ids)
            row["forced_action"] = rows[0]["forced_action"]
            steps.extend(rows)
            episodes.append(row)
            evaluator.extend(truth)
    return RunOutput({"steps": steps, "episodes": episodes, "evaluator": evaluator}, None)


def run_first_action(
    folder: str | Path,
    agents: Sequence[str],
    *,
    episodes: Sequence[int] = FIRST_ACTION_EPISODES,
    workers: int = 1,
) -> Path:
    """Run (or resume) the forced-first-action probe for ``agents`` of a finished folder.

    Only episodes the expert was present for in full (schedule "present") are replayed. The
    learners must keep no knowledge besides P(expert prefers red): an equal or given cue
    accuracy, not an inferred one.
    """
    manifest = Results(Path(folder)).manifest
    for agent in manifest["settings"]["agents"]:
        if agent["name"] in agents and agent.get("reliability", "equal") == "inferred":
            raise ValueError("the first-action probe cannot restore an inferred cue accuracy")
    config, results, run_tasks = _open_probe(
        folder, "first_action", agents, {"episodes": list(episodes)}
    )
    chosen = set(int(e) for e in episodes)
    present = {
        (row["run_id"], int(row["episode"]))
        for row in read_table(folder, "episodes")
        if row["agent"] in agents and row["schedule"] == "present" and int(row["episode"]) in chosen
    }
    actual: dict[str, dict[int, int]] = defaultdict(dict)
    for row in read_table(folder, "steps"):
        key = (row["run_id"], int(row["episode"]))
        if key in present and int(row["step"]) == 1:
            actual[row["run_id"]][key[1]] = int(row["action"])
    knowledge = _knowledge_before(folder, agents)
    run_all(
        results,
        run_tasks,
        _FirstActionTask(config, dict(knowledge), dict(actual)),
        run_id=lambda task: task.run_id,
        workers=workers,
    )
    return Path(results.path)


@dataclass(frozen=True)
class _FirstActionTask:
    config: Mapping[str, Any]
    knowledge: Mapping[str, Mapping[int, float]]
    actual: Mapping[str, Mapping[int, int]]

    def __call__(self, task: RunTask) -> RunOutput:
        return simulate_first_action_run(
            self.config,
            self.knowledge.get(task.run_id, {}),
            self.actual.get(task.run_id, {}),
            task,
        )


# ---- Re-planned decisions (hedging and horizon) ----


def _check_replayable(folder: str | Path, agents: Sequence[str]) -> Mapping[str, Any]:
    """The trained folder's manifest, after checking each agent's belief can be rebuilt.

    A decision is rebuilt from the knowledge the learner kept (P(expert prefers red)) and the
    episode's saved observations, so the learner must infer the expert's goal and keep nothing
    else: no inferred cue accuracy, no own cues.
    """
    manifest = Results(Path(folder)).manifest
    if manifest["realization"] != "world_learning":
        raise ValueError("probes are defined for world learning only")
    names = {str(agent["name"]): agent for agent in manifest["settings"]["agents"]}
    for name in agents:
        if name not in names:
            raise ValueError(f"{folder} has no agents {[a for a in agents if a not in names]}")
        agent = names[name]
        if agent["kind"] not in INFERS_PREFERENCE:
            raise ValueError(f"{name}: only learners that infer the expert's goal can be replayed")
        if agent.get("reliability", "equal") == "inferred":
            raise ValueError(f"{name}: an inferred cue accuracy cannot be restored")
        if agent.get("own_cue_accuracy") is not None:
            raise ValueError(f"{name}: own cues are not restored by this probe")
    return manifest


def _parse_symbol(value: str) -> int | str:
    """A saved social observation: a node index, or OUT_OF_VIEW / ABSENT."""
    try:
        return int(value)
    except ValueError:
        return value


def _rebuilt_learner(
    config: Mapping[str, Any],
    agent: Mapping[str, Any],
    expert: Mapping[str, Any],
    *,
    p_red: float | None,
    expert_steps: int,
    earlier: Sequence[Mapping[str, str]],
    tie_rng: np.random.Generator,
) -> Any:
    """The learner as it was just before the step after ``earlier``.

    It starts the episode with the kept ``p_red`` (None: its own prior, episode 0) and
    receives each earlier saved step through its own ``observe``.
    """
    learner = start_world_learner(config, agent, expert)
    if p_red is not None:
        learner.p_red = p_red
    learner.start_episode(expert_steps=expert_steps, tie_rng=tie_rng)
    for row in earlier:
        learner.observe(
            int(row["step"]),
            int(row["position"]),
            row["local_observation"],
            _parse_symbol(row["expert_observation"]),
        )
    return learner


def _action_values(
    learner: Any, step: int, horizon: int, alpha: float | None = None, beta: float | None = None
) -> np.ndarray:
    """Root action values of ``learner``'s decision at ``step`` with its look-ahead set to
    ``horizon`` (and, when given, its information weights); the loop's own ``decide`` call."""
    settings, weights = learner.settings, (learner.alpha, learner.beta)
    learner.settings = replace(settings, learner_horizon=horizon)
    if alpha is not None and beta is not None:
        learner.alpha, learner.beta = alpha, beta
    try:
        _, parts = learner.decide(step)
    finally:
        learner.settings, (learner.alpha, learner.beta) = settings, weights
    return np.array([-np.inf if v is None else float(v) for v in parts["action_values"]])


def _saved_values(row: Mapping[str, str]) -> np.ndarray:
    return np.array([-np.inf if v is None else float(v) for v in json.loads(row["action_values"])])


def _max_difference(rebuilt: np.ndarray, saved: np.ndarray) -> float:
    """Largest absolute difference of finite values; infinite when the legal moves differ."""
    if not np.array_equal(np.isfinite(rebuilt), np.isfinite(saved)):
        return float("inf")
    finite = np.isfinite(rebuilt)
    return float(np.max(np.abs(rebuilt[finite] - saved[finite])))


def wait_and_best_move(values: np.ndarray, position: int) -> tuple[float, float, int]:
    """Value of staying at ``position``, of the best other move, and that move's destination."""
    moves = [d for d in range(len(values)) if d != position and np.isfinite(values[d])]
    best = max(moves, key=lambda d: values[d])
    return float(values[position]), float(values[best]), best


def _saved_episodes(
    folder: str | Path, run_id: str
) -> tuple[dict[int, dict[str, str]], dict[int, dict[str, str]], dict[int, list[dict[str, str]]]]:
    """One saved run's episode rows, evaluator episode rows and step rows (by episode, in order)."""
    tables, _ = read_run(folder, run_id)
    episodes = {int(r["episode"]): r for r in tables["episodes"]}
    truth = {int(r["episode"]): r for r in tables["evaluator"] if r["step"] == ""}
    steps: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in tables["steps"]:
        steps[int(row["episode"])].append(row)
    for rows in steps.values():
        rows.sort(key=lambda row: int(row["step"]))
    return episodes, truth, steps


def _agent_of(run_id: str) -> str:
    return run_id.rsplit("-seed", 1)[0]


def _kept_before(episodes: Mapping[int, Mapping[str, str]], episode: int) -> float | None:
    """P(expert prefers red) when ``episode`` began; None at episode 0 (the learner's prior)."""
    return float(episodes[episode - 1]["p_expert_red"]) if episode > 0 else None


# ---- Hedging ----


def hedging_sample(
    folder: str | Path,
    agents: Sequence[str],
    *,
    steps: Sequence[int] = HEDGING_STEPS,
    per_cell: int = HEDGING_PER_CELL,
) -> dict[str, list[tuple[int, int]]]:
    """{run: [(episode, step)]}: sampled in-arm waits of blue-expert episodes of the trained folder.

    A wait is a step whose destination is the learner's position before it; in-arm means that
    position is neither the hub nor a patch; only steps while the expert is present count. The
    sample is ``per_cell`` waits (all, if fewer) per agent, step and expert's initial belief
    (true or false), drawn without replacement from ``stream_rng(root, key, "sample")`` with key
    ``hedging:<agent>:step<k>:false<0|1>``, over waits in run and episode order.
    """
    manifest = _check_replayable(folder, agents)
    root = int(manifest["settings"]["run"]["root_seed"])
    patches = set(world_settings(manifest["settings"]).graph.patches)
    cells: dict[tuple[str, int, bool], list[tuple[str, int]]] = defaultdict(list)
    for run_id in finished_runs(folder):
        if _agent_of(run_id) not in agents:
            continue
        episodes, truth, by_episode = _saved_episodes(folder, run_id)
        for episode, rows in by_episode.items():
            present_for = int(episodes[episode]["expert_steps"])
            if present_for == 0 or truth[episode]["expert_preference"] != "blue":
                continue
            false = truth[episode]["false_belief"] == "True"
            previous = 0
            for row in rows:
                step = int(row["step"])
                if (
                    step in steps
                    and step <= present_for
                    and previous != 0
                    and previous not in patches
                    and int(row["action"]) == previous
                ):
                    cells[_agent_of(run_id), step, false].append((run_id, episode))
                previous = int(row["position"])
    sample: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for (agent, step, false), found in sorted(cells.items()):
        rng = stream_rng(root, f"hedging:{agent}:step{step}:false{int(false)}", "sample")
        take = min(per_cell, len(found))
        for index in sorted(rng.choice(len(found), take, replace=False)):
            run_id, episode = found[int(index)]
            sample[run_id].append((episode, step))
    return {run_id: sorted(decisions) for run_id, decisions in sample.items()}


def replan_wait(
    config: Mapping[str, Any],
    agent: Mapping[str, Any],
    expert: Mapping[str, Any],
    run_tables: tuple[
        Mapping[int, Mapping[str, str]],
        Mapping[int, Mapping[str, str]],
        Mapping[int, Sequence[Mapping[str, str]]],
    ],
    episode: int,
    step: int,
    *,
    key: str,
) -> dict[str, Any]:
    """Re-plan one saved decision at the loop's look-ahead and at the rest of the episode.

    ``run_tables``: ``_saved_episodes`` of the run; ``key``: the episode's stream key (the tie
    draw, which does not change the values). Gaps are the value of waiting at the position the
    learner stood on minus the best other move.
    """
    episodes, truth, by_episode = run_tables
    settings = world_settings(config)
    rows = by_episode[episode]
    learner = _rebuilt_learner(
        config,
        agent,
        expert,
        p_red=_kept_before(episodes, episode),
        expert_steps=int(episodes[episode]["expert_steps"]),
        earlier=rows[: step - 1],
        tie_rng=stream_rng(int(config["run"]["root_seed"]), key, "ties"),
    )
    here = int(rows[step - 2]["position"])
    remaining = settings.steps_per_episode - step + 1
    loop_horizon = min(settings.learner_horizon, remaining)
    loop = _action_values(learner, step, loop_horizon)
    full = _action_values(learner, step, remaining)
    wait_loop, move_loop, _ = wait_and_best_move(loop, here)
    wait_full, move_full, best_full = wait_and_best_move(full, here)

    def listed(values: np.ndarray) -> str:
        return json.dumps([float(v) if np.isfinite(v) else None for v in values])

    return {
        "episode": episode,
        "step": step,
        "expert_goal": truth[episode]["expert_preference"],
        "false_belief": truth[episode]["false_belief"] == "True",
        "position": here,
        "rebuild_max_abs_diff": _max_difference(loop, _saved_values(rows[step - 1])),
        "loop_horizon": loop_horizon,
        "full_horizon": remaining,
        "gap_loop": wait_loop - move_loop,
        "gap_full": wait_full - move_full,
        "best_move_full": best_full,
        "values_loop": listed(loop),
        "values_full": listed(full),
    }


def simulate_hedging_run(
    config: Mapping[str, Any],
    trained_folder: str | Path,
    decisions: Sequence[tuple[int, int]],
    task: RunTask,
) -> RunOutput:
    """Re-planned waits of one trained run (``decisions``: (episode, step))."""
    root, seed = int(config["run"]["root_seed"]), task.seed
    expert = expert_of(root, seed, config)
    run_tables = _saved_episodes(trained_folder, task.run_id)
    rows = [
        {
            "run_id": task.run_id,
            "agent": task.agent["name"],
            "seed": seed,
            **replan_wait(
                config,
                task.agent,
                expert,
                run_tables,
                episode,
                step,
                key=f"seed{seed}:episode{episode}",
            ),
        }
        for episode, step in decisions
    ]
    return RunOutput({"replans": rows}, None)


def run_hedging(
    folder: str | Path,
    agents: Sequence[str],
    *,
    steps: Sequence[int] = HEDGING_STEPS,
    per_cell: int = HEDGING_PER_CELL,
    workers: int = 1,
) -> Path:
    """Run (or resume) the hedging probe for ``agents`` of a finished folder."""
    sample = hedging_sample(folder, agents, steps=steps, per_cell=per_cell)
    if not sample:
        raise ValueError(f"{folder} holds no in-arm waits of {list(agents)} at steps {list(steps)}")
    config, results, run_tasks = _open_probe(
        folder,
        "hedging",
        agents,
        {"steps": [int(s) for s in steps], "per_cell": per_cell},
        runs=set(sample),
    )
    run_all(
        results,
        run_tasks,
        _HedgingTask(config, str(folder), sample),
        run_id=lambda task: task.run_id,
        workers=workers,
    )
    return Path(results.path)


@dataclass(frozen=True)
class _HedgingTask:
    config: Mapping[str, Any]
    trained: str
    decisions: Mapping[str, Sequence[tuple[int, int]]]

    def __call__(self, task: RunTask) -> RunOutput:
        return simulate_hedging_run(self.config, self.trained, self.decisions[task.run_id], task)


# ---- Horizon ----


def horizon_states(
    folder: str | Path,
    agents: Sequence[str],
    *,
    quantiles: Sequence[float] = HORIZON_QUANTILES,
    late: int = HORIZON_LATE,
    goals: Sequence[str] = HORIZON_GOALS,
) -> dict[str, list[dict[str, Any]]]:
    """{run: states}: step-1 decisions of late expert-present episodes at quantiles of the kept
    P(expert prefers red), within each agent and expert goal (evaluator truth).

    States of a group are sorted by that probability (ties in run and episode order) and the
    state at rank ``round(q (n - 1))`` is taken for each quantile q. Picks with the same
    probability give the same values (a step-1 decision depends on nothing else), so only the first
    is kept; ``picks`` counts how many quantiles it stands for.
    """
    _check_replayable(folder, agents)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for run_id in finished_runs(folder):
        if _agent_of(run_id) not in agents:
            continue
        episodes, truth, by_episode = _saved_episodes(folder, run_id)
        for episode, rows in by_episode.items():
            if episode < late or episodes[episode]["schedule"] != "present":
                continue
            goal = truth[episode]["expert_preference"]
            groups[_agent_of(run_id), goal].append(
                {
                    "agent": _agent_of(run_id),
                    "run_id": run_id,
                    "episode": episode,
                    "expert_goal": goal,
                    "p_red_start": float(episodes[episode - 1]["p_expert_red"]),
                    "p_red_after_step1": float(rows[0]["p_expert_red"]),
                    "saved_values": json.loads(rows[0]["action_values"]),
                }
            )
    states: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (agent, goal), group in sorted(groups.items()):
        if goal not in goals:
            continue
        group.sort(key=lambda state: state["p_red_start"])
        ranks = sorted({int(round(q * (len(group) - 1))) for q in quantiles})
        taken: dict[float, dict[str, Any]] = {}
        for rank in ranks:
            state = group[rank]
            if state["p_red_start"] in taken:
                taken[state["p_red_start"]]["picks"] += 1
            else:
                taken[state["p_red_start"]] = {
                    **state,
                    "quantile_rank": rank,
                    "group_size": len(group),
                    "picks": 1,
                }
        for state in taken.values():
            states[state["run_id"]].append(state)
    return dict(states)


def simulate_horizon_run(
    config: Mapping[str, Any], states: Sequence[Mapping[str, Any]], task: RunTask
) -> RunOutput:
    """Each chosen step-1 state of one trained run, planned at every look-ahead and weight pair.

    The learner is at the hub, starts the episode with the kept P(expert prefers red) and the
    expert is present all episode, as in the trained run's present episodes.
    """
    probe, settings = config["probe"], world_settings(config)
    root, seed = int(config["run"]["root_seed"]), task.seed
    expert = expert_of(root, seed, config)
    loop_horizon = min(settings.learner_horizon, settings.steps_per_episode)
    rows = []
    for state in states:
        episode = int(state["episode"])
        learner = _rebuilt_learner(
            config,
            task.agent,
            expert,
            p_red=float(state["p_red_start"]),
            expert_steps=settings.steps_per_episode,
            earlier=[],
            tie_rng=stream_rng(root, f"seed{seed}:episode{episode}", "ties"),
        )
        own = (float(learner.alpha), float(learner.beta))
        weights = [tuple(w) for w in probe["weights"]] if probe["weights"] else [own, (0.0, 0.0)]
        for alpha, beta in dict.fromkeys(weights):
            for horizon in probe["horizons"]:
                values = _action_values(learner, 1, int(horizon), alpha, beta)
                wait, move, destination = wait_and_best_move(values, 0)
                rebuilt = horizon == loop_horizon and (alpha, beta) == own
                rows.append(
                    {
                        "run_id": task.run_id,
                        "agent": task.agent["name"],
                        "seed": seed,
                        "episode": episode,
                        "expert_goal": state["expert_goal"],
                        "quantile_rank": state["quantile_rank"],
                        "group_size": state["group_size"],
                        "picks": state["picks"],
                        "p_red_start": state["p_red_start"],
                        "p_red_after_step1": state["p_red_after_step1"],
                        "alpha": alpha,
                        "beta": beta,
                        "horizon": int(horizon),
                        "wait": wait,
                        "best_move": move,
                        "best_move_to": destination,
                        "wait_minus_move": wait - move,
                        "values": json.dumps(
                            [float(v) if np.isfinite(v) else None for v in values]
                        ),
                        "saved_max_abs_diff": (
                            _max_difference(
                                values,
                                np.array(
                                    [
                                        -np.inf if v is None else float(v)
                                        for v in state["saved_values"]
                                    ]
                                ),
                            )
                            if rebuilt
                            else None
                        ),
                    }
                )
    return RunOutput({"decisions": rows}, None)


def run_horizon(
    folder: str | Path,
    agents: Sequence[str],
    *,
    horizons: Sequence[int] | None = None,
    weights: Sequence[tuple[float, float]] | None = None,
    quantiles: Sequence[float] = HORIZON_QUANTILES,
    late: int = HORIZON_LATE,
    workers: int = 1,
) -> Path:
    """Run (or resume) the horizon probe for ``agents`` of a finished folder.

    ``horizons`` default to the loop's look-ahead and the whole episode; ``weights`` (alpha,
    beta pairs) to each agent's own and (0, 0).
    """
    manifest = _check_replayable(folder, agents)
    settings = world_settings(manifest["settings"])
    steps_per_episode = settings.steps_per_episode
    chosen = (
        sorted({min(settings.learner_horizon, steps_per_episode), steps_per_episode})
        if horizons is None
        else list(horizons)
    )
    if any(not 1 <= h <= steps_per_episode for h in chosen):
        raise ValueError(f"look-aheads must lie in 1..{steps_per_episode}")
    states = horizon_states(folder, agents, quantiles=quantiles, late=late)
    if not states:
        raise ValueError(f"{folder} holds no late expert-present states of {list(agents)}")
    config, results, run_tasks = _open_probe(
        folder,
        "horizon",
        agents,
        {
            "horizons": [int(h) for h in chosen],
            "weights": [] if weights is None else [[float(a), float(b)] for a, b in weights],
            "quantiles": [float(q) for q in quantiles],
            "late": late,
        },
        runs=set(states),
    )
    run_all(
        results,
        run_tasks,
        _HorizonTask(config, states),
        run_id=lambda task: task.run_id,
        workers=workers,
    )
    return Path(results.path)


@dataclass(frozen=True)
class _HorizonTask:
    config: Mapping[str, Any]
    states: Mapping[str, Sequence[Mapping[str, Any]]]

    def __call__(self, task: RunTask) -> RunOutput:
        return simulate_horizon_run(self.config, self.states[task.run_id], task)
