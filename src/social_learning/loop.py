"""The per-step loop, episodes and runs for both realizations.

Every step: the agents choose from their current beliefs, the world moves them, and the learner
observes (its own local observation and the expert's position when visible), infers states,
updates its belief about the expert, takes its social learning step (persistent knowledge), and
plans the next action from the newest knowledge.

* An **episode** is one map (world learning) or one layout (preference learning); it ends when
  the learner eats or after ``steps_per_episode`` steps.
* A **run** is one seeded learner lifetime of ``episodes_per_run`` episodes. The expert is present
  in an episode with probability ``p_expert``; in world learning a present episode is an
  expert-leaves episode with probability ``p_leaves``. One schedule per seed, shared by every
  agent.
* All randomness comes from named streams of (root_seed, seed, ...), so every agent of a seed
  sees the same maps, layouts, cues, expert, schedule, slips and tie draws.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from social_learning.agent import Agent
from social_learning.envs.foraging import (
    MAPS,
    ForagingWorld,
    Graph,
    Map,
    draw_cues,
    draw_map,
    graph,
    local_label,
    social_channel,
    social_observation,
)
from social_learning.learners import (
    PreferenceLearner,
    PreferenceSettings,
    WorldSettings,
    realized_utility,
    world_learner,
)
from social_learning.models import preferences as pref
from social_learning.models.world import advance_expert, initialize_expert
from social_learning.planning.si import expert_destination
from social_learning.runs import (
    RunOutput,
    load_config,
    open_results,
    run_all,
    stream_rng,
)

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RunTask:
    """One run: one agent setting and one seed."""

    agent: Mapping[str, Any]
    seed: int

    @property
    def run_id(self) -> str:
        return f"{self.agent['name']}-seed{self.seed:03d}"


def expert_schedule(root_seed: int, seed: int, run: Mapping[str, Any]) -> list[str]:
    """Per episode "present", "absent" or "leaves" (present for the first ``leave_after`` steps).

    One schedule per seed, shared by every learner. Both draws are taken every episode.
    """
    if float(run.get("p_leaves", 0.0)) > 0 and int(run.get("leave_after", 0)) < 1:
        raise ValueError("expert-leaves episodes need leave_after >= 1")
    presence = stream_rng(root_seed, f"seed{seed}", "expert_presence")
    leaving = stream_rng(root_seed, f"seed{seed}", "expert_leaves")
    out = []
    for _ in range(int(run["episodes_per_run"])):
        present = presence.random() < float(run["p_expert"])
        leaves = leaving.random() < float(run.get("p_leaves", 0.0))
        out.append("absent" if not present else "leaves" if leaves else "present")
    return out


# ---- World learning ----


def world_settings(config: Mapping[str, Any]) -> WorldSettings:
    """Settings from a config. ``[world] expert_cue_accuracies`` (E10) lists the values each
    run's expert cue accuracy is drawn from; without it every expert has ``cue_accuracy``."""
    w, e, learner = config["world"], config["expert"], config["learner"]
    accuracies = tuple(float(a) for a in w.get("expert_cue_accuracies", [w["cue_accuracy"]]))
    if not accuracies or any(not 1 / 3 <= a <= 1 for a in accuracies):
        raise ValueError("expert cue accuracies must lie in [1/3, 1]")
    return WorldSettings(
        graph=graph(tuple(w["arms"])),
        steps_per_episode=int(config["run"]["steps_per_episode"]),
        cue_accuracy=float(w["cue_accuracy"]),
        expert_cue_accuracies=accuracies,
        radius=int(w["radius"]),
        social_noise=float(w["social_noise"]),
        expert_horizon=int(e["horizon"]),
        learner_horizon=int(learner["horizon"]),
        reward=float(learner["reward"]),
        move_cost=float(learner["move_cost"]),
    )


def oracle_utility(settings: WorldSettings, map_: Map) -> float:
    """Evaluator: utility of walking the shortest path to red."""
    depth = settings.graph.depth(settings.graph.patches[map_.index("red")])
    return settings.reward - settings.move_cost * depth


def false_belief(map_mass: tuple[float, ...], preference: str, map_: Map) -> bool:
    """Evaluator: the expert's initial most probable patch for its colour is wrong."""
    by_patch = [sum(m for c, m in zip(MAPS, map_mass) if c[p] == preference) for p in range(3)]
    return int(np.argmax(by_patch)) != map_.index(preference)


def expert_steps(schedule: str, run: Mapping[str, Any]) -> int:
    steps = int(run["steps_per_episode"])
    return {"present": steps, "absent": 0, "leaves": int(run.get("leave_after", 0))}[schedule]


def world_episode(
    config: Mapping[str, Any],
    learner: Any,
    expert: Mapping[str, Any],
    schedule: str,
    episode_key: str,
    ids: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Simulate one world-learning episode; returns its step rows, episode row, evaluator rows.

    ``expert``: the run's expert, ``{"preference", "cue_accuracy"}`` (``expert_of``). Every draw
    comes from the episode's named streams (``episode_key``), so learners that share a key share
    the map, the expert's cues, the learner's own cues, expert slips, channel noise and tie draws.
    The expert knows its own cue accuracy.
    """
    run, settings = config["run"], world_settings(config)
    root, graph_ = int(run["root_seed"]), settings.graph
    expert_preference, accuracy = str(expert["preference"]), float(expert["cue_accuracy"])
    map_ = draw_map(stream_rng(root, episode_key, "map"))
    cues = draw_cues(map_, stream_rng(root, episode_key, "cues"), accuracy)
    world = ForagingWorld(
        graph_,
        {patch: label for patch, label in zip(graph_.patches, map_)},
        learner_eats=("red",),
        expert_eats=(),
        learner_rng=stream_rng(root, episode_key, "learner_slips"),
        expert_rng=stream_rng(root, episode_key, "expert_slips"),
    )
    state = initialize_expert(cues, accuracy)
    initial_belief = state.map_mass
    present_for = expert_steps(schedule, run)
    channel_rng = stream_rng(root, episode_key, "social_noise")
    own: dict[str, Any] = {}
    if learner.own_cue_accuracy is not None:
        own_cues = draw_cues(
            map_, stream_rng(root, episode_key, "learner_cues"), learner.own_cue_accuracy
        )
        learner.receive_own_cues(own_cues)  # the learner's own observation, before the episode
        own = {"own_cues": list(own_cues)}
    learner.start_episode(expert_steps=present_for, tie_rng=stream_rng(root, episode_key, "ties"))
    if own:
        own["initial_map_marginal"] = learner.summary()["map_marginal"]
    steps, evaluator = [], []
    for step in range(1, settings.steps_per_episode + 1):
        destination, parts = learner.decide(step)
        world.step_learner(destination)
        present = step <= present_for
        if present:
            move = expert_destination(graph_, state, expert_preference, settings.expert_horizon)
            world.step_expert(move)
            state = advance_expert(graph_, state, move, local_label(graph_, map_, world.expert))
        local = local_label(graph_, map_, world.learner)
        raw = social_observation(
            graph_, world.learner, world.expert, radius=settings.radius, expert_present=present
        )
        social = social_channel(raw, graph_, settings.social_noise, channel_rng)
        evidence = learner.observe(step, world.learner, local, social)
        summary = learner.summary()
        steps.append(
            {
                **ids,
                "step": step,
                "schedule": schedule,
                "expert_present": present,
                "action": destination,
                "position": world.learner,
                "local_observation": local,
                "expert_observation": social,
                **parts,
                **evidence,
                "p_expert_red": summary.get("p_expert_red"),
                "map_marginal": summary.get("map_marginal"),
            }
        )
        evaluator.append(
            {
                **ids,
                "step": step,
                "expert_position": world.expert if present else None,
                "expert_map_mass": list(state.map_mass) if present else None,
                "raw_expert_observation": raw,
            }
        )
        if world.learner_ate:
            break
    utility = (
        settings.reward * float(world.learner_ate == "red")
        - settings.move_cost * world.learner_moves
    )
    episode = {
        **ids,
        "schedule": schedule,
        "expert_present": schedule != "absent",
        "expert_steps": present_for,
        "ate": world.learner_ate or "",
        "steps": step,
        "moves": world.learner_moves,
        "utility": utility,
        "p_expert_red": learner.summary().get("p_expert_red"),
        **own,
    }
    if "p_expert_accuracy" in learner.summary():
        episode["p_expert_accuracy"] = learner.summary()["p_expert_accuracy"]
    oracle = oracle_utility(settings, map_)
    varied = len(settings.expert_cue_accuracies) > 1
    evaluator.append(
        {
            **ids,
            "step": None,
            "map": list(map_),
            "cues": list(cues),
            "expert_preference": expert_preference,
            "false_belief": false_belief(initial_belief, expert_preference, map_),
            "oracle_utility": oracle,
            "regret": oracle - utility,
            **({"expert_cue_accuracy": accuracy} if varied else {}),
        }
    )
    return steps, episode, evaluator


def expert_of(root: int, seed: int, config: Mapping[str, Any]) -> dict[str, Any]:
    """The seed's expert: its preference and cue accuracy (one draw each, shared by every
    learner of the seed). The accuracy is drawn only when the config varies it (E10)."""
    draw = stream_rng(root, f"seed{seed}", "expert_preference").random()
    preference = "blue" if draw < float(config["world"]["p_expert_blue"]) else "red"
    accuracies = world_settings(config).expert_cue_accuracies
    index = 0
    if len(accuracies) > 1:
        index = int(
            stream_rng(root, f"seed{seed}", "expert_cue_accuracy").integers(len(accuracies))
        )
    return {"preference": preference, "cue_accuracy": accuracies[index]}


def start_world_learner(
    config: Mapping[str, Any], agent: Mapping[str, Any], expert: Mapping[str, Any]
) -> Any:
    """A world learner with its run-start records: a given cue accuracy (E10) is told here."""
    learner = world_learner(dict(agent), world_settings(config))
    if learner.reliability == "given":
        learner.receive_accuracy(float(expert["cue_accuracy"]))  # declared record
    return learner


def simulate_world_run(config: Mapping[str, Any], task: RunTask) -> RunOutput:
    run = config["run"]
    root, seed = int(run["root_seed"]), task.seed
    expert = expert_of(root, seed, config)
    learner = start_world_learner(config, task.agent, expert)
    steps, episodes, evaluator = [], [], []
    beliefs: dict[str, list[Any]] = {"map_marginal": [], "p_expert_red": []}
    for episode, schedule in enumerate(expert_schedule(root, seed, run)):
        ids = {"run_id": task.run_id, "agent": task.agent["name"], "seed": seed, "episode": episode}
        rows, row, truth = world_episode(
            config, learner, expert, schedule, f"seed{seed}:episode{episode}", ids
        )
        steps.extend(rows)
        episodes.append(row)
        evaluator.extend(truth)
        summary = learner.summary()
        beliefs["map_marginal"].append(summary.get("map_marginal", [np.nan] * 6))
        beliefs["p_expert_red"].append(summary.get("p_expert_red", np.nan))
    arrays = {name: np.asarray(values, dtype=np.float64) for name, values in beliefs.items()}
    return RunOutput({"steps": steps, "episodes": episodes, "evaluator": evaluator}, arrays)


# ---- Preference learning ----


def preference_settings(config: Mapping[str, Any]) -> PreferenceSettings:
    """Settings from a config. Refuses a step limit that makes running out of time likely.

    Option values assume the agent keeps going until it arrives, so P(not reaching the deepest
    patch with one step spent waiting) must stay below ``pref.TRUNCATION_LIMIT`` for both rho.
    """
    p, e, learner = config["world"], config["expert"], config["learner"]
    steps, depth = int(config["run"]["steps_per_episode"]), int(p["corridor_length"])
    for who in ("learner_rho", "expert_rho"):
        missed = pref.truncation_probability(depth, float(p[who]), steps - 1)
        if missed > pref.TRUNCATION_LIMIT:
            raise ValueError(
                f"steps_per_episode = {steps} is too short for {who} = {p[who]}: P(not reaching "
                f"depth {depth} after waiting) = {missed:.3g} > {pref.TRUNCATION_LIMIT}"
            )
    own = learner["own_preference"]
    return PreferenceSettings(
        grid=pref.PreferenceGrid(int(learner["grid_resolution"]), float(learner["kappa_max"])),
        steps_per_episode=steps,
        wait_cost=float(learner["wait_cost"]),
        learner_rho=float(p["learner_rho"]),
        expert_rho=float(p["expert_rho"]),
        expert_gamma=float(e["gamma"]),
        assumed_gamma=float(learner["assumed_gamma"]),
        observation_noise=float(p["observation_noise"]),
        learner_preference=(float(own[0]), float(own[1])),
    )


def _first_move(graph_: Any, position: int) -> int:
    """The expert's first move as an option observation: toward red, toward blue, or at the hub."""
    arm = graph_.arm_of(position)
    return 2 if arm is None else int(arm)


EXPERT_RULES = ("preference", "nearest_food")


def expert_rule(config: Mapping[str, Any]) -> str:
    """The expert's decision rule, ``[expert] rule``: "preference" (native softmax over its
    (w, kappa) option values; the default) or "nearest_food" (the closer food, outside the
    learners' family). Learners are never told the rule."""
    rule = str(config["expert"].get("rule", "preference"))
    if rule not in EXPERT_RULES:
        raise ValueError(f"unknown expert rule {rule!r}; choose from {EXPERT_RULES}")
    return rule


@dataclass(frozen=True)
class PreferenceEpisode:
    """One episode's world: the layout, food positions, the expert's rule and the episode's
    named streams."""

    settings: PreferenceSettings
    graph: Graph
    layout: pref.Layout
    root: int
    key: str
    rule: str

    @property
    def target(self) -> dict[str, int]:
        return {
            "red": self.graph.node_at(0, self.layout.red_depth),
            "blue": self.graph.node_at(1, self.layout.blue_depth),
        }

    def world(self) -> ForagingWorld:
        """A fresh world on this episode's slip streams (every agent of the seed gets the same)."""
        return ForagingWorld(
            self.graph,
            {node: label for label, node in self.target.items()},
            learner_eats=("red", "blue"),
            expert_eats=("red", "blue"),
            learner_rng=stream_rng(self.root, self.key, "learner_slips"),
            expert_rng=stream_rng(self.root, self.key, "expert_slips"),
            learner_rho=self.settings.learner_rho,
            expert_rho=self.settings.expert_rho,
        )

    def expert_option(self, truth: NDArray[np.float64] | None) -> str:
        """The expert's option, drawn from its own law on the episode's ``expert_choice`` stream."""
        choice_rng = stream_rng(self.root, self.key, "expert_choice")
        if truth is None:  # nearest-food expert: no preference
            return pref.OPTIONS[int(choice_rng.choice(3, p=pref.nearest_food_choice(self.layout)))]
        utilities = pref.option_utilities(truth, self.layout, self.settings.expert_rho)
        expert = Agent.options(utilities, gamma=self.settings.expert_gamma, stochastic=True)
        q_pi, _ = expert.option_values()
        choice_seed = int(choice_rng.integers(2**31))
        return pref.OPTIONS[expert.sample_option(q_pi, choice_seed)]

    def expert_truth(self, truth: NDArray[np.float64] | None) -> dict[str, Any]:
        """Evaluator: the expert's true (w, kappa) and regime, or its rule when it has neither."""
        if truth is None:
            return {
                "true_w": None,
                "true_kappa": None,
                "true_regime": None,
                "expert_rule": self.rule,
            }
        regime = int(pref.regimes(truth, self.layout, self.settings.expert_rho))
        return {
            "true_w": float(truth[0]),
            "true_kappa": float(truth[1]),
            "true_regime": pref.OPTIONS[regime],
        }

    def true_record_law(self, truth: NDArray[np.float64] | None) -> NDArray[np.float64]:
        """Evaluator: P(record) under the expert's true law, dynamics and channel noise."""
        s = self.settings
        if truth is None:
            choice = pref.nearest_food_choice(self.layout)[None]
            law = pref.record_probabilities(choice, s.expert_rho, s.observation_noise)[0]
            return np.asarray(law, dtype=np.float64)
        model = pref.ExpertModel(
            rho=s.expert_rho,
            gamma=s.expert_gamma,
            noise=s.observation_noise,
        )
        return np.asarray(model.probabilities(truth[None], self.layout)[0], dtype=np.float64)


def preference_episode(
    episode: PreferenceEpisode,
    learner: PreferenceLearner,
    truth: NDArray[np.float64] | None,
    present: bool,
    ids: Mapping[str, Any],
    task_value: NDArray[np.float64] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Simulate one episode; returns its step, episode and evaluator rows.

    With a task value c* (preference acquisition) the evaluator also scores the episode under c*: task utility (food
    value under c* minus its distance and waiting costs), the oracle's expected value (the best
    option under c*, no waiting) and their difference, task regret.

    The expert's record (its first move) is drawn on every expert-present episode through the
    channel; the learner observes it only if it watched. Every learner's prediction of it is scored before any update (prequential).
    """
    settings, graph_, layout, target = (
        episode.settings,
        episode.graph,
        episode.layout,
        episode.target,
    )
    world = episode.world()
    expert_option = episode.expert_option(truth) if present else None
    noise_rng = stream_rng(episode.root, episode.key, "observation_noise")
    learner.start_episode(layout, present, stream_rng(episode.root, episode.key, "ties"))
    predictive = learner.predict() if present else None
    steps, evaluator = [], []
    committed: str | None = None
    waited = False
    record: int | None = None
    for step in range(1, settings.steps_per_episode + 1):
        parts: dict[str, Any] = {}
        action = committed
        if committed is None:
            action, parts = learner.decide(step)
            waited = waited or action == "wait"
            committed = None if action == "wait" else action
        world.step_learner(
            graph_.toward(world.learner, target[committed])
            if committed in target
            else world.learner
        )
        if expert_option in target:
            world.step_expert(graph_.toward(world.expert, target[str(expert_option)]))
        if step == 1 and present:
            record = _noisy(
                _first_move(graph_, world.expert), settings.observation_noise, noise_rng
            )
        observed, log_evidence = None, None
        if action == "wait" and record is not None:
            visible = social_observation(
                graph_, world.learner, world.expert, radius=1, expert_present=present
            )
            if isinstance(visible, int):
                observed = record
                log_evidence = learner.observe_expert(record)
        steps.append(
            {
                **ids,
                "step": step,
                "expert_present": present,
                "action": action,
                "position": world.learner,
                "expert_observation": observed,
                **parts,
                "expert_log_evidence": log_evidence,
            }
        )
        evaluator.append(
            {**ids, "step": step, "expert_position": world.expert if present else None}
        )
        if world.learner_ate or committed == "stay":
            break
    # The expert's episode runs its full length whatever the learner did.
    for _ in range(step, settings.steps_per_episode):
        if expert_option in target:
            world.step_expert(graph_.toward(world.expert, target[str(expert_option)]))
    option = committed or "stay"
    utility = realized_utility(
        settings.learner_preference,
        world.learner_ate,
        world.learner_moves,
        settings.wait_cost,
        waited,
    )
    episode_row = {
        **ids,
        "expert_present": present,
        "red_depth": layout.red_depth,
        "blue_depth": layout.blue_depth,
        "option": option,
        "waited": waited,
        "watch_information": learner.watch_information,
        "ate": world.learner_ate or "",
        "steps": step,
        "moves": world.learner_moves,
        "utility": utility,
        **learner.summary(),
    }
    scored = predictive is not None and record is not None
    task: dict[str, Any] = {}
    if task_value is not None:
        task_utility = realized_utility(
            task_value, world.learner_ate, world.learner_moves, settings.wait_cost, waited
        )
        oracle = float(np.max(pref.option_utilities(task_value, layout, settings.learner_rho)))
        task = {
            "task_w": float(task_value[0]),
            "task_kappa": float(task_value[1]),
            "task_utility": task_utility,
            "oracle_task_utility": oracle,
            "task_regret": oracle - task_utility,
        }
    evaluator.append(
        {
            **ids,
            "step": None,
            **episode.expert_truth(truth),
            "expert_option": expert_option,
            "expert_ate": world.expert_ate,
            "expert_record": record,
            "log_score": float(np.log(predictive[record])) if scored else None,  # type: ignore[index]
            "oracle_log_score": (
                float(np.log(episode.true_record_law(truth)[record])) if scored else None
            ),
            **task,
        }
    )
    return {"steps": steps, "episodes": [episode_row], "evaluator": evaluator}


def simulate_preference_run(config: Mapping[str, Any], task: RunTask) -> RunOutput:
    run, settings = config["run"], preference_settings(config)
    root, seed, key = int(run["root_seed"]), task.seed, f"seed{task.seed}"
    rule = expert_rule(config)
    truth = None
    if rule == "preference":
        draw = stream_rng(root, key, "expert_preference")
        truth = np.array([draw.uniform(0.0, 1.0), draw.uniform(0.0, settings.grid.kappa_max)])
    task_value = task_value_of(config, truth, root, key)
    corridor = int(config["world"]["corridor_length"])
    graph_ = graph((corridor, corridor))
    learner = PreferenceLearner(
        task.agent["kind"],
        settings,
        alpha=float(task.agent.get("alpha", 1.0)),
        beta=float(task.agent.get("beta", 1.0)),
        models_noise=bool(task.agent.get("models_noise", True)),
        watch=str(task.agent.get("watch", "policy")),
        trust=float(task.agent.get("trust", 0.0)),
        act=str(task.agent.get("act", "own")),
    )
    checkpoints = set(int(e) for e in config["learner"].get("posterior_checkpoints", []))
    all_layouts = pref.layouts(corridor)
    tables: dict[str, list[dict[str, Any]]] = {"steps": [], "episodes": [], "evaluator": []}
    snapshots: dict[str, Any] = {}
    for index, schedule in enumerate(expert_schedule(root, seed, run)):
        episode_key = f"{key}:episode{index}"
        layout = all_layouts[
            int(stream_rng(root, episode_key, "layout").integers(len(all_layouts)))
        ]
        episode = PreferenceEpisode(settings, graph_, layout, root, episode_key, rule)
        ids = {"run_id": task.run_id, "agent": task.agent["name"], "seed": seed, "episode": index}
        rows = preference_episode(episode, learner, truth, schedule != "absent", ids, task_value)
        for name, table in rows.items():
            tables[name].extend(table)
        if index in checkpoints and learner.kind in ("dynamics_equal", "dynamics_given"):
            snapshots[f"posterior_episode{index}"] = np.exp(learner.log_mass).astype(np.float32)
    return RunOutput(tables, snapshots or None)


def task_value_of(
    config: Mapping[str, Any], truth: NDArray[np.float64] | None, root: int, key: str
) -> NDArray[np.float64] | None:
    """Evaluator: the run's task value c* (preference acquisition). ``[world] task_value``: "none"
    (no task value), "expert"
    (c* = c_E, aligned) or "independent" (c* drawn from the prior, misaligned)."""
    rule = str(config["world"].get("task_value", "none"))
    if rule == "none":
        return None
    if rule == "expert":
        if truth is None:
            raise ValueError('task_value = "expert" needs an expert with a preference')
        return np.array(truth, dtype=np.float64)
    if rule == "independent":
        draw = stream_rng(root, key, "task_value")
        kappa_max = float(config["learner"]["kappa_max"])
        return np.array([draw.uniform(0.0, 1.0), draw.uniform(0.0, kappa_max)])
    raise ValueError(f"unknown task_value rule {rule!r}")


def _noisy(observed: int, noise: float, rng: np.random.Generator) -> int:
    """With probability ``noise`` replace the observation by one of the other two."""
    if noise and rng.random() < noise:
        return int((observed + 1 + rng.integers(2)) % 3)
    return observed


# ---- Configs ----


def tasks(config: Mapping[str, Any]) -> list[RunTask]:
    return [
        RunTask(agent, seed)
        for seed in range(int(config["run"]["runs"]))
        for agent in config["agents"]
    ]


def results_folder(config: Mapping[str, Any], output_root: str | Path | None = None) -> Path:
    """``smoke/<realization>/<config>/`` for a smoke run, else
    ``<label>/data/<realization>/<config>/``, under ``results/`` unless ``output_root`` is given."""
    base = Path(output_root) if output_root else ROOT / "results"
    realization, name = str(config["realization"]), str(config["config_name"])
    if config["scale_name"] == "smoke":
        return base / "smoke" / realization / name
    if config.get("label") is None:
        raise ValueError(
            "pilot and full runs need a config at configs/<label>/<realization>/<name>.toml "
            "(label: paper, diagnostics or future)"
        )
    return base / str(config["label"]) / "data" / realization / name


def run_config(
    config_path: str | Path,
    *,
    scale: str,
    output_root: str | Path | None = None,
    workers: int = 1,
) -> Path:
    """Run (or resume) every agent and seed of one config at one scale, in ``workers`` processes."""
    config = load_config(config_path, scale=scale)
    simulate = {
        "world_learning": simulate_world_run,
        "preference_learning": simulate_preference_run,
    }[config["realization"]]
    run_tasks = tasks(config)
    results = open_results(
        results_folder(config, output_root), config, [t.run_id for t in run_tasks]
    )
    run_all(
        results,
        run_tasks,
        partial(simulate, config),
        run_id=lambda task: task.run_id,
        workers=workers,
    )
    return Path(results.path)
