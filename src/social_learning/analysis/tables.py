"""Load saved runs into per-episode records and compute the planned metrics and contrasts.

Pairing: every agent of a config shares each seed's worlds, expert, schedule and tie draws, so
contrasts are differences within a seed (one value per run), with a 95% bootstrap interval.

Coverage: every agent row reports expected and completed runs. A contrast row reports four
counts: expected pairs (seeds in the manifest), completed pairs (both arms finished), subset
pairs (completed pairs where both arms have an episode in the subset, e.g. blue-expert runs) and
eligible pairs (subset pairs where both arms have the metric). Run coverage and subset
eligibility are separate: a blue-expert contrast over every finished run is complete with about
half the seeds. Status: "missing arm" (an arm has no finished run), "no eligible pairs",
"partial" (some expected runs unfinished), "missing values" (a subset pair lacks the metric),
otherwise "complete".
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from social_learning.analysis.stats import bootstrap_mean_interval, paired_contrast
from social_learning.envs.foraging import Graph, graph
from social_learning.runs import Results, finished_runs, read_table

Record = dict[str, Any]


def _number(value: str) -> Any:
    if value in ("", "None"):
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() and "." not in value and "e" not in value else number


def parse_rows(rows: Sequence[Mapping[str, str]]) -> list[Record]:
    return [{key: _number(value) for key, value in row.items()} for row in rows]


def realization(folder: str | Path) -> str:
    return str(Results(Path(folder)).manifest["realization"])


TRUTH_COLUMNS = (
    "regret",
    "oracle_utility",
    "log_score",
    "oracle_log_score",
    "task_utility",
    "oracle_task_utility",
    "task_regret",
)


def load_episodes(folder: str | Path) -> list[Record]:
    """One record per (run, episode): learner outcome joined with evaluator truth.

    Evaluator per-episode columns arrive as ``truth_<name>``; scores (regret, oracle_utility,
    log_score, oracle_log_score) keep their names. Preference learning adds kappa_error,
    w_error, mass_on_true_regime (None when the expert has no true (w, kappa), e.g. the
    nearest-food expert), expert_observations_before and watched (1.0 when the learner watched);
    world learning adds cumulative_utility, expert_log_evidence (per-episode mean over steps with
    a social score), waited_first (1.0 when the first action was a wait) and p_true_goal (the
    learner's probability of the expert's true goal at the episode's end).
    """
    episodes = parse_rows(read_table(folder, "episodes"))
    truth = {
        (row["run_id"], row["episode"]): row
        for row in parse_rows(read_table(folder, "evaluator"))
        if row.get("step") is None
    }
    for row in episodes:
        evaluator = truth[(row["run_id"], row["episode"])]
        row.update({f"truth_{k}": v for k, v in evaluator.items() if k not in TRUTH_COLUMNS})
        row.update({k: evaluator[k] for k in TRUTH_COLUMNS if k in evaluator})
    if realization(folder) == "preference_learning":
        _add_preference_columns(episodes)
    else:
        _add_world_columns(folder, episodes)
    return episodes


def _error(estimate: Any, truth: Any) -> float | None:
    return None if estimate is None or truth is None else abs(float(estimate) - float(truth))


def _add_preference_columns(episodes: list[Record]) -> None:
    seen: dict[str, int] = defaultdict(int)
    for row in episodes:
        row["expert_observations_before"] = seen[row["run_id"]]
        if row["expert_present"] and row.get("waited"):
            seen[row["run_id"]] += 1
        row["watched"] = float(bool(row.get("waited")))
        row["kappa_error"] = _error(row.get("mean_kappa"), row["truth_true_kappa"])
        row["w_error"] = _error(row.get("mean_w"), row["truth_true_w"])
        regime = row["truth_true_regime"]  # None for an expert without (w, kappa): not applicable
        row["mass_on_true_regime"] = None if regime is None else row.get(f"regime_{regime}")


def _add_world_columns(folder: str | Path, episodes: list[Record]) -> None:
    """Lifetime utility, mean social log score and the outcome parts of utility.

    Outcome parts: ``ate_red``, ``ate_blue``, ``ate_nothing`` (0 or 1), ``moves`` and
    ``first_arm_red`` (1 when the first arm the learner entered holds red; 0 when it entered
    none). Utility = reward x ate_red - move_cost x moves exactly. Expert-leaves episodes split
    utility exactly at the expert's departure: ``utility_before_leaving`` + ``utility_after_leaving``
    = ``utility`` (each part counts red eaten and moves made in its own steps; an episode that
    ended while the expert was present has utility after leaving 0), plus
    ``ended_before_leaving`` (0 or 1).
    """
    settings = Results(Path(folder)).manifest["settings"]
    graph_ = graph(tuple(settings["world"]["arms"]))
    reward, move_cost = float(settings["learner"]["reward"]), float(
        settings["learner"]["move_cost"]
    )
    total: dict[str, float] = defaultdict(float)
    for row in episodes:
        total[row["run_id"]] += float(row["utility"])
        row["cumulative_utility"] = total[row["run_id"]]
    scores: dict[tuple[str, int], list[float]] = defaultdict(list)
    paths: dict[tuple[str, int], list[Record]] = defaultdict(list)
    for step in load_steps(folder):
        paths[(step["run_id"], step["episode"])].append(step)
        if step.get("expert_log_evidence") is not None:
            scores[(step["run_id"], step["episode"])].append(float(step["expert_log_evidence"]))
    for row in episodes:
        key = (row["run_id"], row["episode"])
        values = scores.get(key)
        row["expert_log_evidence"] = float(np.mean(values)) if values else None
        path = sorted(paths[key], key=lambda step: int(step["step"]))
        # Every episode starts at the hub (node 0); action 0 at the first step stays there.
        row["waited_first"] = float(int(path[0]["action"]) == 0) if path else None
        if row.get("p_expert_red") is not None:
            p_red = float(row["p_expert_red"])
            row["p_true_goal"] = p_red if row["truth_expert_preference"] == "red" else 1.0 - p_red
        row.update(outcome_parts(graph_, row, path, row["truth_map"]))
        if row["schedule"] == "leaves":
            row.update(leaving_split(row, path, reward, move_cost))


def outcome_parts(
    graph_: Graph, row: Record, path: Sequence[Record], map_: Any
) -> dict[str, float]:
    labels = json.loads(map_) if isinstance(map_, str) else list(map_)
    arms = [graph_.arm_of(int(step["position"])) for step in path]
    first = next((arm for arm in arms if arm is not None), None)
    return {
        "ate_red": float(row["ate"] == "red"),
        "ate_blue": float(row["ate"] == "blue"),
        "ate_nothing": float(row["ate"] in ("", None)),
        "first_arm_red": float(first is not None and labels[first] == "red"),
    }


def leaving_split(
    row: Record, path: Sequence[Record], reward: float, move_cost: float
) -> dict[str, float]:
    """Utility before and after the expert leaves (they add up to the episode's utility)."""
    left = int(row["expert_steps"])
    position, before, after = 0, 0, 0
    for step in path:
        moved = int(int(step["action"]) != position)
        if int(step["step"]) <= left:
            before += moved
        else:
            after += moved
        position = int(step["position"])
    ended_before = int(row["steps"]) <= left
    red = reward * float(row["ate"] == "red")
    return {
        "ended_before_leaving": float(ended_before),
        "utility_before_leaving": red * ended_before - move_cost * before,
        "utility_after_leaving": red * (not ended_before) - move_cost * after,
    }


def agent_of(run_id: str) -> str:
    return run_id.rsplit("-seed", 1)[0]


def seed_of(run_id: str) -> str:
    return str(int(run_id.rsplit("-seed", 1)[1]))


def coverage(folder: str | Path) -> dict[str, dict[str, set[str]]]:
    """{agent: {"expected": seeds, "completed": seeds}} from the manifest and finished runs."""
    manifest = Results(Path(folder)).manifest
    out: dict[str, dict[str, set[str]]] = {
        str(agent["name"]): {"expected": set(), "completed": set()}
        for agent in manifest["settings"]["agents"]
    }
    for run_id in manifest["run_ids"]:
        out[agent_of(run_id)]["expected"].add(seed_of(run_id))
    for run_id in finished_runs(folder):
        out[agent_of(run_id)]["completed"].add(seed_of(run_id))
    return out


def load_steps(folder: str | Path) -> list[Record]:
    return parse_rows(read_table(folder, "steps"))


def run_means(
    episodes: Sequence[Record], metric: str, keep: Callable[[Record], bool] = lambda row: True
) -> dict[str, dict[str, float]]:
    """{agent: {seed: mean of metric over kept episodes}}."""
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in episodes:
        if keep(row) and row.get(metric) is not None:
            values[row["agent"]][str(row["seed"])].append(float(row[metric]))
    return {
        agent: {seed: float(np.mean(v)) for seed, v in seeds.items()}
        for agent, seeds in values.items()
    }


def pair_status(expected: int, completed: int, subset: int, eligible: int, arms: bool) -> str:
    if not arms:
        return "missing arm"
    if eligible == 0:
        return "no eligible pairs"
    if completed < expected:
        return "partial"
    return "complete" if eligible == subset else "missing values"


def subset_seeds(episodes: Sequence[Record], keep: Callable[[Record], bool]) -> dict[str, set[str]]:
    """{agent: seeds with at least one episode in the subset}."""
    seeds: dict[str, set[str]] = defaultdict(set)
    for row in episodes:
        if keep(row):
            seeds[row["agent"]].add(str(row["seed"]))
    return seeds


def run_status(completed: int, expected: int) -> str:
    if completed == 0:
        return "missing arm"
    return "complete" if completed >= expected else "partial"


WORLD_OTHERS = ("copier", "preference_equal", "preference_inferred", "true_belief")

PLANNED = {
    "preference_learning": [
        ("dynamics_equal", "prior", "log_score", "present"),
        ("dynamics_equal", "copier", "log_score", "present"),
        ("dynamics_given", "dynamics_equal", "log_score", "present"),
        ("dynamics_given", "dynamics_equal", "kappa_error", "all"),
        ("dynamics_equal_ignores_noise", "dynamics_equal", "log_score", "present"),
        # Preference acquisition (exploratory): task utility, present and absent.
        *(
            (treatment, control, "task_utility", subset)
            for subset in ("present", "absent")
            for treatment, control in (
                ("dynamics_equal_trust05", "dynamics_equal_trust0"),
                ("dynamics_equal_trust1", "dynamics_equal_trust0"),
                ("dynamics_given_trust05", "dynamics_given_trust0"),
                ("dynamics_given_trust1", "dynamics_given_trust0"),
                ("dynamics_given_trust1", "dynamics_equal_trust1"),
                ("dynamics_equal_trust1", "copier"),
                ("dynamics_given_trust1", "copier"),
            )
        ),
    ],
    "world_learning": [
        ("preference_inferred", "true_belief", "utility", "present"),
        ("preference_inferred", "true_belief", "expert_log_evidence", "present"),
        ("preference_inferred", "true_belief", "utility", "present_false_belief"),
        ("preference_inferred", "true_belief", "utility", "present_true_belief"),
        ("preference_inferred", "preference_equal", "utility", "present_blue"),
        ("preference_inferred", "aif_baseline", "utility", "present"),
        ("copier", "aif_baseline", "utility", "present"),
        ("preference_inferred", "aif_baseline", "utility", "leaves"),
        ("preference_inferred", "copier", "utility", "leaves"),
        ("preference_inferred", "aif_baseline", "utility_before_leaving", "leaves"),
        ("preference_inferred", "copier", "utility_before_leaving", "leaves"),
        ("preference_inferred", "aif_baseline", "utility_after_leaving", "leaves"),
        ("preference_inferred", "copier", "utility_after_leaving", "leaves"),
        ("preference_inferred", "aif_baseline", "ended_before_leaving", "leaves"),
        ("preference_inferred", "copier", "ended_before_leaving", "leaves"),
        *((other, "aif_baseline", "utility", "absent") for other in WORLD_OTHERS),
    ],
}


def _present(row: Record) -> bool:
    return bool(row["expert_present"])


SUBSETS: dict[str, Callable[[Record], bool]] = {
    "all": lambda row: True,
    "present": _present,
    "present_only": lambda row: row.get("schedule") == "present",
    "leaves": lambda row: row.get("schedule") == "leaves",
    "absent": lambda row: not row["expert_present"],
    "present_blue": lambda row: _present(row) and row.get("truth_expert_preference") == "blue",
    "present_false_belief": lambda row: _present(row) and row.get("truth_false_belief") is True,
    "present_true_belief": lambda row: _present(row) and row.get("truth_false_belief") is False,
}


def primary_metric(folder: str | Path) -> str:
    return "log_score" if realization(folder) == "preference_learning" else "utility"


def primary_subset(folder: str | Path) -> str:
    return "present" if realization(folder) == "preference_learning" else "all"


def _contrast_rows(
    folder: str | Path,
    episodes: Sequence[Record],
    planned: Sequence[tuple[str, str, str, str]],
) -> list[Record]:
    """Paired contrasts (treatment minus control) with expected, completed, eligible pairs."""
    runs = coverage(folder)
    rows: list[Record] = []
    for treatment, control, metric, subset in planned:
        if treatment not in runs or control not in runs:
            continue  # this config does not include the arm at all
        expected = runs[treatment]["expected"] & runs[control]["expected"]
        completed = runs[treatment]["completed"] & runs[control]["completed"]
        means = run_means(episodes, metric, SUBSETS[subset])
        present = subset_seeds(episodes, SUBSETS[subset])
        in_subset = completed & present.get(treatment, set()) & present.get(control, set())
        eligible = in_subset & set(means.get(treatment, {})) & set(means.get(control, {}))
        arms_finished = bool(runs[treatment]["completed"] and runs[control]["completed"])
        row: Record = {
            "treatment": treatment,
            "control": control,
            "metric": metric,
            "episodes": subset,
            "expected_pairs": len(expected),
            "completed_pairs": len(completed),
            "subset_pairs": len(in_subset),
            "eligible_pairs": len(eligible),
            "status": pair_status(
                len(expected), len(completed), len(in_subset), len(eligible), arms_finished
            ),
        }
        if eligible:
            row.update(
                paired_contrast(
                    {s: means[treatment][s] for s in eligible},
                    {s: means[control][s] for s in eligible},
                )
            )
        else:
            row.update({"runs": 0, "mean": None, "lower": None, "upper": None})
        rows.append(row)
    return rows


def contrasts(folder: str | Path) -> list[Record]:
    """Planned paired contrasts for the arms this config includes: the realization's standard
    list plus the config's own ``[[contrasts]]`` (treatment, control, metric, episodes)."""
    declared = [
        (str(c["treatment"]), str(c["control"]), str(c["metric"]), str(c["episodes"]))
        for c in Results(Path(folder)).manifest["settings"].get("contrasts", [])
    ]
    unknown = [c for c in declared if c[3] not in SUBSETS]
    if unknown:
        raise ValueError(f"unknown episode subsets in [[contrasts]]: {unknown}")
    planned = [*PLANNED[realization(folder)], *declared]
    return _contrast_rows(folder, load_episodes(folder), list(dict.fromkeys(planned)))


def _swept(folder: str | Path) -> list[dict[str, Any]]:
    """Agents of an alpha/beta-swept kind: default target, no trust, no own cues and
    an equal cue accuracy (E10)."""
    agents = Results(Path(folder)).manifest["settings"]["agents"]
    plain = [
        agent
        for agent in agents
        if "alpha" in agent
        and "beta" in agent
        and agent.get("target", "joint") == "joint"
        and not {"trust", "own_cue_accuracy", "reliability"} & set(agent)
    ]
    kinds = [agent["kind"] for agent in plain]
    return [agent for agent in plain if kinds.count(agent["kind"]) > 2]


def ablation_settings(folder: str | Path) -> dict[str, tuple[float, float]]:
    """{agent: (alpha, beta)} when the config sweeps alpha/beta settings of one learner kind."""
    return {
        str(agent["name"]): (float(agent["alpha"]), float(agent["beta"]))
        for agent in _swept(folder)
    }


def target_ablations(folder: str | Path) -> list[tuple[str, str]]:
    """(target-ablation agent, its (1, 1) joint-target reference) pairs."""
    agents = Results(Path(folder)).manifest["settings"]["agents"]
    reference = {
        agent["kind"]: str(agent["name"])
        for agent in agents
        if (agent.get("alpha"), agent.get("beta")) == (1.0, 1.0)
        and agent.get("target", "joint") == "joint"
    }
    return [
        (str(agent["name"]), reference[agent["kind"]])
        for agent in agents
        if agent.get("target", "joint") != "joint" and agent["kind"] in reference
    ]


def ablation_contrasts(folder: str | Path) -> list[Record]:
    """Each alpha/beta setting against (1, 1) and against the no-information-value setting.

    The second reference is (0, 0) when the config has it (world learning) and otherwise
    (1, 0) (preference learning, where alpha has nothing to act on). World learning scores
    utility on expert-present and on all episodes; preference learning scores log_score on
    expert-present episodes. A beta-target ablation is compared with its (1, 1) reference.
    """
    settings = ablation_settings(folder)
    metric = primary_metric(folder)
    subsets = ("present", "all") if metric == "utility" else ("present",)
    by_value = {value: name for name, value in settings.items()}
    references = [by_value.get((1.0, 1.0)), by_value.get((0.0, 0.0), by_value.get((1.0, 0.0)))]
    planned = [
        (name, reference, metric, subset)
        for subset in subsets
        for reference in references
        if reference is not None
        for name in settings
        if name != reference
    ]
    planned += [
        (name, reference, metric, subset)
        for name, reference in target_ablations(folder)
        for subset in subsets
    ]
    return _contrast_rows(folder, load_episodes(folder), planned)


OUTCOME_PARTS = ("ate_red", "moves", "ate_blue", "ate_nothing", "first_arm_red")


def decomposition(folder: str | Path) -> list[Record]:
    """Outcome split of every world utility contrast, one row per contrast.

    For the same eligible pairs: d_utility = reward x d_ate_red - move_cost x d_moves exactly
    (``identity_gap`` is the numerical difference); beside it the changes in P(blue), P(nothing)
    and P(first arm entered holds red). Columns ``d_<part>`` are mean paired differences.
    """
    if realization(folder) != "world_learning":
        return []
    settings = Results(Path(folder)).manifest["settings"]["learner"]
    reward, move_cost = float(settings["reward"]), float(settings["move_cost"])
    episodes = load_episodes(folder)
    planned = [
        (treatment, control, subset)
        for treatment, control, metric, subset in PLANNED["world_learning"]
        if metric == "utility"
    ]
    planned += [
        (row["treatment"], row["control"], row["episodes"])
        for row in ablation_contrasts(folder)
        if row["metric"] == "utility"
    ]
    rows: list[Record] = []
    for treatment, control, subset in planned:
        parts = _contrast_rows(
            folder,
            episodes,
            [(treatment, control, m, subset) for m in ("utility", *OUTCOME_PARTS)],
        )
        if not parts or parts[0]["mean"] is None:
            continue
        by_metric = {part["metric"]: part for part in parts}
        row: Record = {
            "treatment": treatment,
            "control": control,
            "episodes": subset,
            "eligible_pairs": by_metric["utility"]["eligible_pairs"],
            "status": by_metric["utility"]["status"],
            "d_utility": by_metric["utility"]["mean"],
            "lower": by_metric["utility"]["lower"],
            "upper": by_metric["utility"]["upper"],
        }
        row.update({f"d_{part}": by_metric[part]["mean"] for part in OUTCOME_PARTS})
        row["identity_gap"] = row["d_utility"] - (
            reward * row["d_ate_red"] - move_cost * row["d_moves"]
        )
        rows.append(row)
    return rows


def _entropy(masses: Sequence[float]) -> float:
    p = np.asarray(masses, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def information_by_state(folder: str | Path) -> list[Record]:
    """Where social information arrives in world learning (descriptive).

    Per agent and expert presence, grouped three ways (``by``): step number, position (hub or
    arm:depth) and whether the expert was in view (the raw symbol from the evaluator, before
    channel noise). Each group reports steps, the share with the expert in view, the mean raw
    social information of the chosen action (``expert_information``, nats), the mean raw map
    information (``world_information``) and the mean drop in map-belief entropy over the step
    (before step 1: log 6, the uniform map prior, or the entropy of the learner's starting map
    belief when it has cues of its own).
    """
    if realization(folder) != "world_learning":
        return []
    settings = Results(Path(folder)).manifest["settings"]
    graph_ = graph(tuple(settings["world"]["arms"]))
    truth = parse_rows(read_table(folder, "evaluator"))
    raw = {
        (row["run_id"], row["episode"], row["step"]): row["raw_expert_observation"]
        for row in truth
        if row.get("step") is not None
    }
    start_entropy = {
        (row["run_id"], row["episode"]): _entropy(json.loads(row["initial_map_marginal"]))
        for row in parse_rows(read_table(folder, "episodes"))
        if row.get("initial_map_marginal") is not None
    }
    groups: dict[tuple[str, str, str, Any], list[tuple[float, float, float, float]]] = defaultdict(
        list
    )
    before: dict[tuple[str, int], float] = {}
    for step in load_steps(folder):
        episode = (step["run_id"], step["episode"])
        prior = before.get(episode, start_entropy.get(episode, float(np.log(6))))
        after = _entropy(json.loads(step["map_marginal"]))
        before[episode] = after
        visible = isinstance(raw[(step["run_id"], step["episode"], step["step"])], int)
        position = int(step["position"])
        arm = graph_.arm_of(position)
        where = "hub" if arm is None else f"arm{arm}:depth{graph_.depth(position)}"
        values = (
            float(visible),
            float(step.get("expert_information") or 0.0),
            float(step.get("world_information") or 0.0),
            prior - after,
        )
        presence = "present" if step["expert_present"] else "absent"
        for by, value in (("step", int(step["step"])), ("position", where), ("visible", visible)):
            groups[(step["agent"], presence, by, value)].append(values)
    rows: list[Record] = []
    for (agent, presence, by, value), items in sorted(groups.items(), key=lambda kv: str(kv[0])):
        array = np.asarray(items)
        rows.append(
            {
                "agent": agent,
                "expert": presence,
                "by": by,
                "value": value,
                "steps": len(items),
                "visible_share": float(array[:, 0].mean()),
                "expert_information": float(array[:, 1].mean()),
                "world_information": float(array[:, 2].mean()),
                "map_entropy_drop": float(array[:, 3].mean()),
            }
        )
    return rows


def _last_episode(episodes: Sequence[Record], metric: str) -> dict[str, dict[str, float]]:
    """{agent: {seed: metric at the run's last episode}}."""
    last: dict[str, dict[str, Record]] = defaultdict(dict)
    for row in episodes:
        last[row["agent"]][str(row["seed"])] = row
    return {
        agent: {
            seed: float(row[metric]) for seed, row in seeds.items() if row.get(metric) is not None
        }
        for agent, seeds in last.items()
    }


def _lifetime(episodes: Sequence[Record]) -> dict[str, dict[str, float]]:
    """{agent: {seed: utility summed over the run}} (the last cumulative utility)."""
    return _last_episode(episodes, "cumulative_utility")


def _watch_rates(episodes: Sequence[Record]) -> dict[str, dict[str, float]]:
    flagged = [{**row, "watched": float(bool(row.get("waited")))} for row in episodes]
    return run_means(flagged, "watched", _present)


def _summary_extras(
    folder: str | Path, episodes: Sequence[Record]
) -> dict[str, dict[str, dict[str, float]]]:
    """Extra per-agent, per-seed measures reported beside the primary metric."""
    if realization(folder) == "preference_learning":
        return {
            "kappa_error_last": _last_episode(episodes, "kappa_error"),
            "watch_rate": _watch_rates(episodes),
        }
    return {
        "utility_present": run_means(episodes, "utility", SUBSETS["present"]),
        "utility_absent": run_means(episodes, "utility", SUBSETS["absent"]),
        "lifetime_utility": _lifetime(episodes),
        "regret": run_means(episodes, "regret"),
    }


def agent_summary(folder: str | Path) -> list[Record]:
    """Mean primary metric per agent with a bootstrap interval over runs, and run coverage.

    World learning: utility on all episodes, with present and absent means kept apart, lifetime
    utility per run and regret. Preference learning: log_score on expert-present episodes, the
    kappa error at the last episode and the watch rate on expert-present episodes.
    """
    episodes = load_episodes(folder)
    metric, subset = primary_metric(folder), primary_subset(folder)
    means = run_means(episodes, metric, SUBSETS[subset])
    extras = _summary_extras(folder, episodes)
    rows = []
    for agent, runs in coverage(folder).items():
        seeds = means.get(agent, {})
        row: Record = {
            "agent": agent,
            "metric": metric,
            "episodes": subset,
            "expected_runs": len(runs["expected"]),
            "completed_runs": len(runs["completed"]),
            "status": run_status(len(runs["completed"]), len(runs["expected"])),
            "runs": len(seeds),
            "mean": None,
            "lower": None,
            "upper": None,
        }
        if seeds:
            row["mean"], row["lower"], row["upper"] = bootstrap_mean_interval(
                list(seeds.values()), resamples=2000
            )
        for name, table in extras.items():
            values = list(table.get(agent, {}).values())
            row[name] = float(np.mean(values)) if values else None
        rows.append(row)
    return rows


WORLD_NATS = (
    "world_information",
    "expert_information",
    "preference_information",
    "expert_state_information",
)
WORLD_WEIGHTED = ("weighted_world_information", "weighted_expert_information")


def mechanism(folder: str | Path) -> list[Record]:
    """How each agent gathered information.

    Preference learning: watch rate on expert-present episodes, mean EIG when it watched, and
    watch rate in each quarter of the run. World learning: per agent, separately for
    expert-present and expert-absent steps, the mean raw nats of each information term and the
    mean alpha/beta-weighted contributions (never pooled across presence, never divided).
    """
    if realization(folder) == "preference_learning":
        return _watching_rows(load_episodes(folder))
    return _information_rows(load_steps(folder))


def _watching_rows(episodes: Sequence[Record]) -> list[Record]:
    last = max((int(row["episode"]) for row in episodes), default=0) + 1
    rows: list[Record] = []
    for agent in sorted({row["agent"] for row in episodes}):
        mine = [row for row in episodes if row["agent"] == agent and row["expert_present"]]
        if not mine:
            continue
        watched = [row for row in mine if row.get("waited")]
        record: Record = {
            "agent": agent,
            "present_episodes": len(mine),
            "watch_rate": len(watched) / len(mine),
            "eig_when_watched": _mean(row.get("watch_information") for row in watched),
        }
        for quarter in range(4):
            low, high = quarter * last / 4, (quarter + 1) * last / 4
            part = [row for row in mine if low <= int(row["episode"]) < high]
            record[f"watch_rate_q{quarter + 1}"] = _mean(
                float(bool(row.get("waited"))) for row in part
            )
        rows.append(record)
    return rows


def _information_rows(steps: Sequence[Record]) -> list[Record]:
    rows: list[Record] = []
    for agent in sorted({row["agent"] for row in steps}):
        for present in (True, False):
            mine = [
                row for row in steps if row["agent"] == agent and row["expert_present"] is present
            ]
            if not mine:
                continue
            record: Record = {
                "agent": agent,
                "expert": "present" if present else "absent",
                "steps": len(mine),
            }
            for name in (*WORLD_NATS, *WORLD_WEIGHTED):
                record[name] = _mean(row.get(name) for row in mine)
            rows.append(record)
    return rows


def _mean(values: Any) -> float | None:
    numbers = [float(v) for v in values if v is not None]
    return float(np.mean(numbers)) if numbers else None


def write_csv(path: Path, rows: Sequence[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: dict[str, None] = {}
    for row in rows:
        columns.update(dict.fromkeys(row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _number_cell(value: Any) -> str:
    return "" if value is None else f"{value:.4f}"


def _interval(row: Record) -> str:
    if row.get("mean") is None:
        return ""
    return f"[{row['lower']:.4f}, {row['upper']:.4f}]"


def _contrast_table(title: str, rows: Sequence[Record]) -> list[str]:
    return [
        f"## {title}",
        "",
        "| Treatment | Control | Metric | Episodes | Pairs (eligible/subset/completed/expected) | Mean | 95% interval | Status |",
        "| --- | --- | --- | --- | ---: | ---: | --- | --- |",
        *(
            f"| {r['treatment']} | {r['control']} | {r['metric']} | {r['episodes']} | "
            f"{r['eligible_pairs']}/{r['subset_pairs']}/{r['completed_pairs']}/{r['expected_pairs']} | "
            f"{_number_cell(r['mean'])} | {_interval(r)} | {r['status']} |"
            for r in rows
        ),
        "",
    ]


def _mechanism_table(rows: Sequence[Record]) -> list[str]:
    if not rows:
        return []
    columns = [key for key in rows[0] if key != "agent"]
    return [
        "## Mechanism",
        "",
        "| Agent | " + " | ".join(columns) + " |",
        "| --- | " + " | ".join("---:" for _ in columns) + " |",
        *(
            f"| {r['agent']} | "
            + " | ".join(
                _number_cell(r[c]) if isinstance(r[c], float) or r[c] is None else str(r[c])
                for c in columns
            )
            + " |"
            for r in rows
        ),
        "",
    ]


AGENT_COLUMNS = (
    "agent", "metric", "episodes", "expected_runs", "completed_runs", "status",
    "runs", "mean", "lower", "upper",
)  # fmt: skip


PAIR_STATUSES = ("complete", "partial", "missing values", "no eligible pairs", "missing arm")


def _pair_line(rows: Sequence[Record]) -> str:
    """Eligible pairs: subset pairs (both arms finished, both in the subset) with the metric."""
    counts = {name: sum(r["status"] == name for r in rows) for name in PAIR_STATUSES}
    return (
        "Contrasts use eligible pairs: seeds where both arms finished, both have episodes in the "
        "subset and both have the metric. Run coverage (completed of expected) and subset "
        "eligibility (subset of completed) are reported separately. Status: "
        + ", ".join(f"{counts[name]} {name}" for name in PAIR_STATUSES)
        + "."
    )


def _decomposition_table(rows: Sequence[Record]) -> list[str]:
    if not rows:
        return []
    parts = ("d_utility", *(f"d_{part}" for part in OUTCOME_PARTS))
    return [
        "## Outcome decomposition (exploratory)",
        "",
        "d_utility = reward x d_ate_red - move_cost x d_moves (mean paired differences).",
        "",
        "| Treatment | Control | Episodes | Pairs | " + " | ".join(parts) + " |",
        "| --- | --- | --- | ---: | " + " | ".join("---:" for _ in parts) + " |",
        *(
            f"| {r['treatment']} | {r['control']} | {r['episodes']} | {r['eligible_pairs']} | "
            + " | ".join(_number_cell(r[part]) for part in parts)
            + " |"
            for r in rows
        ),
        "",
    ]


def write_summary(folder: str | Path) -> Path:
    """analysis/summary.md plus agents, contrasts, ablation and mechanism CSVs for one folder."""
    root = Path(folder)
    manifest = Results(root).manifest
    out = root / "analysis"
    summary_rows, contrast_rows = agent_summary(root), contrasts(root)
    ablation_rows, mechanism_rows = ablation_contrasts(root), mechanism(root)
    decomposition_rows = decomposition(root)
    tables = {
        "agents.csv": summary_rows,
        "contrasts.csv": contrast_rows,
        "ablation.csv": ablation_rows,
        "mechanism.csv": mechanism_rows,
    }
    if realization(root) == "world_learning":
        tables["decomposition.csv"] = decomposition_rows
        tables["information_by_state.csv"] = information_by_state(root)
    for name, rows in tables.items():
        write_csv(out / name, rows)
    expected = sum(r["expected_runs"] for r in summary_rows)
    completed = sum(r["completed_runs"] for r in summary_rows)
    incomplete = [r["agent"] for r in summary_rows if r["status"] != "complete"]
    coverage_line = (
        f"**Partial:** {completed} of {expected} runs finished; incomplete agents: "
        f"{', '.join(incomplete)}."
        if incomplete
        else f"Complete: {completed} of {expected} runs finished."
    )
    extra = [key for key in summary_rows[0] if key not in AGENT_COLUMNS] if summary_rows else []
    pairs = _pair_line(contrast_rows + ablation_rows)
    lines = [
        f"# {manifest['realization'].replace('_', ' ').title()}: {manifest['config']}",
        "",
        coverage_line,
        "",
        pairs,
        "",
        f"Scales: {', '.join(manifest['scales'])}. Source fingerprint: "
        f"{manifest['source_sha256'][:12]}. Commit: {manifest['git']['commit'][:10]}"
        f"{' (dirty)' if manifest['git']['dirty'] else ''}.",
        "",
        "## Agents",
        "",
        "| Agent | Metric | Episodes | Runs (done/expected) | Mean | 95% interval | "
        + "".join(f"{name} | " for name in extra)
        + "Status |",
        "| --- | --- | --- | ---: | ---: | --- | " + "".join("---: | " for _ in extra) + "--- |",
        *(
            f"| {r['agent']} | {r['metric']} | {r['episodes']} | "
            f"{r['completed_runs']}/{r['expected_runs']} | "
            f"{_number_cell(r['mean'])} | {_interval(r)} | "
            + "".join(f"{_number_cell(r[name])} | " for name in extra)
            + f"{r['status']} |"
            for r in summary_rows
        ),
        "",
        *_contrast_table("Planned contrasts (treatment - control, paired by seed)", contrast_rows),
        *(
            [
                "On expert-leaves episodes, utility before leaving + utility after leaving = "
                "whole-episode utility (after = 0 when the episode ended before the expert "
                "left), so the two contrasts add up to the whole-episode contrast.",
                "",
            ]
            if any(r["metric"] == "utility_after_leaving" for r in contrast_rows)
            else []
        ),
        *(
            _contrast_table(
                "Ablation contrasts (each setting - reference, paired by seed)", ablation_rows
            )
            if ablation_rows
            else []
        ),
        *_decomposition_table(decomposition_rows),
        *_mechanism_table(mechanism_rows),
        "Smoke and pilot scales are for checking the pipeline; their intervals are not results.",
        "",
    ]
    path = out / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "inputs": [str(root / "runs")],
                "source_sha256": manifest["source_sha256"],
                "outputs": ["summary.md", *tables],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path
