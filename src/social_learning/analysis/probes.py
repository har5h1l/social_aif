"""Analysis of probe folders (``social_learning.probes``): paired differences per run.

A probe replays a finished run set with one change and lives inside it, at
``<run set>/probes/<probe>/``; ``root.parent.parent`` is the run set it replays.

**Retained versus reset (E7).** A ``<run set>/probes/retained/`` folder holds, for each trained run and
checkpoint, evaluation episodes played twice on the same streams: with the run's kept P(expert
prefers red) and with it reset to 0.5. Per run, checkpoint and arm the metrics are averaged over
the evaluation episodes; the contrast is retained minus reset, with a paired bootstrap over runs.
Metrics: ``ate_red``, ``first_arm_red`` (reaching red's arm first), ``utility`` and the mean log
score of the expert's observations (``expert_log_evidence``).

**Forced first action (E5).** A ``<run set>/probes/first_action/`` folder holds both arms (wait, best move)
of chosen expert-present episodes. Per agent and episode window: the learner's actual wait rate,
mean utility under each arm, move minus wait (paired by run), the share of episodes where moving
pays more, and the value of the learner's own choice (its arm minus the other). The arm that
matches the actual first action must reproduce the trained episode's utility; mismatches are
counted, never dropped.

**Hedging.** A ``<run set>/probes/hedging/`` folder holds sampled in-arm waits of blue-expert episodes,
each re-planned at the loop's look-ahead and at the rest of the episode (``hedging_replans``): per
agent, step and the expert's initial belief (true or false), the share of waits where a move wins
at the full look-ahead and the mean margin. Decisions whose rebuilt values differ from the saved
ones (``rebuild_max_abs_diff`` above 1e-9) are counted and left out.
``in_arm_wait_counts`` / ``in_arm_wait_steps`` need no replay: they count the saved in-arm waits of
a trained folder and read the gap (saved value of waiting minus the best move) at those waits.

**Horizon.** A ``<run set>/probes/horizon/`` folder holds step-1 decisions planned at several
look-aheads and information weights (``horizon_contrasts``): per agent, expert goal, weights and
look-ahead, the value of waiting at the hub minus the best move (positive: the planner waits).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from social_learning.analysis.stats import bootstrap_mean_interval, paired_contrast
from social_learning.analysis.tables import Record, outcome_parts, parse_rows, write_csv
from social_learning.envs.foraging import graph
from social_learning.loop import world_settings
from social_learning.probes import (
    FIRST_ACTION_EPISODES,
    HEDGING_PER_CELL,
    HEDGING_STEPS,
    HORIZON_LATE,
    HORIZON_QUANTILES,
    RETAINED_CHECKPOINTS,
    run_first_action,
    run_hedging,
    run_horizon,
    run_retained,
)
from social_learning.runs import Results, read_table

METRICS = ("ate_red", "first_arm_red", "utility", "expert_log_evidence")


def _key(row: Record) -> tuple[Any, ...]:
    return (row["run_id"], row["checkpoint"], row["arm"], row["episode"])


def evaluation_episodes(folder: str | Path) -> list[Record]:
    """One record per evaluation episode with its outcome parts and mean social log score."""
    settings = Results(Path(folder)).manifest["settings"]
    graph_ = graph(tuple(settings["world"]["arms"]))
    episodes = parse_rows(read_table(folder, "episodes"))
    maps = {
        _key(row): row["map"]
        for row in parse_rows(read_table(folder, "evaluator"))
        if row.get("step") is None
    }
    paths: dict[tuple[Any, ...], list[Record]] = defaultdict(list)
    for step in parse_rows(read_table(folder, "steps")):
        paths[_key(step)].append(step)
    for row in episodes:
        path = sorted(paths[_key(row)], key=lambda step: int(step["step"]))
        row.update(outcome_parts(graph_, row, path, maps[_key(row)]))
        scores = [
            s["expert_log_evidence"] for s in path if s.get("expert_log_evidence") is not None
        ]
        row["expert_log_evidence"] = float(np.mean(scores)) if scores else None
    return episodes


def retained_contrasts(folder: str | Path, goal: str | None = None) -> list[Record]:
    """Retained minus reset per agent, checkpoint and metric (paired by run).

    ``goal`` ("red" or "blue") keeps only runs whose expert has that goal (evaluator truth).
    """
    goals = {
        _key(row): row["expert_preference"]
        for row in parse_rows(read_table(folder, "evaluator"))
        if row.get("step") is None
    }
    means: dict[tuple[str, int, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    kept: dict[tuple[str, int], list[float]] = defaultdict(list)
    for episode in evaluation_episodes(folder):
        if goal is not None and goals[_key(episode)] != goal:
            continue
        seed = str(episode["seed"])
        if episode["arm"] == "retained" and episode["episode"] == 0:
            kept[(episode["agent"], episode["checkpoint"])].append(
                float(episode["start_p_expert_red"])
            )
        for metric in METRICS:
            if episode.get(metric) is not None:
                key = (episode["agent"], int(episode["checkpoint"]), metric, episode["arm"])
                means[key][seed].append(float(episode[metric]))
    rows: list[Record] = []
    for agent, checkpoint in sorted(kept):
        for metric in METRICS:
            retained = means.get((agent, checkpoint, metric, "retained"), {})
            reset = means.get((agent, checkpoint, metric, "reset"), {})
            seeds = sorted(set(retained) & set(reset))
            row: Record = {
                "agent": agent,
                "checkpoint": checkpoint,
                "metric": metric,
                "mean_kept_p_expert_red": float(np.mean(kept[(agent, checkpoint)])),
                "runs": len(seeds),
                "mean": None,
                "lower": None,
                "upper": None,
            }
            if seeds:
                row.update(
                    paired_contrast(
                        {s: float(np.mean(retained[s])) for s in seeds},
                        {s: float(np.mean(reset[s])) for s in seeds},
                    )
                )
            rows.append(row)
    return rows


WINDOWS = {"all": range(0, 10**6), "0-9": range(0, 10), "30-39": range(30, 40)}


def first_action_contrasts(folder: str | Path) -> list[Record]:
    """Per agent and window: wait rate, arm utilities, move minus wait, value of the choice."""
    root = Path(folder)
    trained = {
        (r["run_id"], r["episode"]): float(r["utility"])
        for r in parse_rows(read_table(root.parent.parent, "episodes"))
    }
    arms: dict[tuple[str, int], dict[str, Record]] = defaultdict(dict)
    for r in parse_rows(read_table(root, "episodes")):
        arms[(r["run_id"], r["episode"])][r["arm"]] = r
    rows: list[Record] = []
    agents = sorted({r["agent"] for pair in arms.values() for r in pair.values()})
    for agent in agents:
        for window, episodes in WINDOWS.items():
            per_run: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            mismatched = 0
            for (run_id, episode), pair in sorted(arms.items()):
                wait, move = pair.get("wait"), pair.get("move")
                if wait is None or move is None or wait["agent"] != agent:
                    continue
                if episode not in episodes:
                    continue
                actual = int(wait["actual_first_action"])
                waited, own = actual == 0, trained[(run_id, episode)]
                for arm in (wait, move):
                    if int(arm["forced_action"]) == actual and float(arm["utility"]) != own:
                        mismatched += 1
                other = move if waited else wait
                seed = str(wait["seed"])
                per_run[seed]["wait"].append(float(wait["utility"]))
                per_run[seed]["move"].append(float(move["utility"]))
                per_run[seed]["waited"].append(float(waited))
                per_run[seed]["move_pays"].append(float(move["utility"] > wait["utility"]))
                per_run[seed]["choice"].append(own - float(other["utility"]))
            if not per_run:
                continue
            mean = {k: {s: float(np.mean(v[k])) for s, v in per_run.items()} for k in
                    ("wait", "move", "waited", "move_pays", "choice")}  # fmt: skip
            row: Record = {
                "agent": agent,
                "episodes": window,
                "runs": len(per_run),
                "episode_pairs": sum(len(v["wait"]) for v in per_run.values()),
                "reproduction_mismatches": mismatched,
                "wait_rate": float(np.mean(list(mean["waited"].values()))),
                "utility_wait": float(np.mean(list(mean["wait"].values()))),
                "utility_move": float(np.mean(list(mean["move"].values()))),
                "move_pays_share": float(np.mean(list(mean["move_pays"].values()))),
            }
            move_minus_wait = paired_contrast(mean["move"], mean["wait"])
            row.update({f"move_minus_wait_{k}": v for k, v in move_minus_wait.items()})
            choice = bootstrap_mean_interval(list(mean["choice"].values()))
            row.update(
                {"choice_value": choice[0], "choice_lower": choice[1], "choice_upper": choice[2]}
            )
            rows.append(row)
    return rows


TIE = 1e-9  # a gap closer to zero than this is a tie
REBUILT = 1e-9  # a rebuilt action value equals the saved one within this
BELIEFS = (("true", False), ("false", True))  # the expert's initial belief about its patch


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if len(values) else None


def hedging_replans(folder: str | Path) -> list[Record]:
    """Re-planned in-arm waits: per agent, step and expert's initial belief ("true", "false", "all").

    ``wait_wins_loop``: waiting still beats the best move at the loop's look-ahead (gap above
    ``TIE``); ``move_wins_full``: a move beats waiting at the look-ahead that covers the rest of the
    episode (gap below ``-TIE``); ``move_margin`` is the mean of ``-gap_full``, so positive means
    moving is worth more. Decisions whose rebuilt values do not equal the saved ones are counted in
    ``excluded_rebuild`` and left out.
    """
    rows = parse_rows(read_table(folder, "replans"))
    out: list[Record] = []
    for agent in sorted({r["agent"] for r in rows}):
        for step in sorted({r["step"] for r in rows if r["agent"] == agent}):
            cell = [r for r in rows if r["agent"] == agent and r["step"] == step]
            for belief, false in (*BELIEFS, ("all", None)):
                chosen = [r for r in cell if false is None or r["false_belief"] == false]
                if not chosen:
                    continue
                kept = [r for r in chosen if r["rebuild_max_abs_diff"] <= REBUILT]
                gaps_loop = [float(r["gap_loop"]) for r in kept]
                gaps_full = [float(r["gap_full"]) for r in kept]
                out.append(
                    {
                        "agent": agent,
                        "step": step,
                        "expert_belief": belief,
                        "decisions": len(kept),
                        "excluded_rebuild": len(chosen) - len(kept),
                        "loop_horizon": kept[0]["loop_horizon"] if kept else None,
                        "full_horizon": kept[0]["full_horizon"] if kept else None,
                        "wait_wins_loop": sum(g > TIE for g in gaps_loop),
                        "move_wins_full": sum(g < -TIE for g in gaps_full),
                        "move_wins_share": _mean([float(g < -TIE) for g in gaps_full]),
                        "mean_gap_loop": _mean(gaps_loop),
                        "mean_gap_full": _mean(gaps_full),
                        "median_gap_full": float(np.median(gaps_full)) if gaps_full else None,
                        "min_gap_full": min(gaps_full, default=None),
                        "max_gap_full": max(gaps_full, default=None),
                        "move_margin": _mean([-g for g in gaps_full]),
                    }
                )
    return out


def _in_arm_waits(folder: str | Path) -> list[Record]:
    """In-arm decisions of blue-expert episodes while the expert is present, from saved runs.

    One record per decision made on an in-arm node (neither hub nor patch): agent, episode key,
    step, whether the look-ahead covered the rest of the episode (``full``), the expert's initial
    belief (``false``), whether the learner waited and ``gap`` = saved value of waiting minus the
    best other move at that decision.
    """
    manifest = Results(Path(folder)).manifest
    settings = world_settings(manifest["settings"])
    patches = set(settings.graph.patches)
    episodes = {(r["run_id"], r["episode"]): r for r in parse_rows(read_table(folder, "episodes"))}
    truth = {
        (r["run_id"], r["episode"]): r
        for r in parse_rows(read_table(folder, "evaluator"))
        if r.get("step") is None
    }
    by_episode: dict[tuple[str, int], list[Record]] = defaultdict(list)
    for row in parse_rows(read_table(folder, "steps")):
        by_episode[(row["run_id"], row["episode"])].append(row)
    out: list[Record] = []
    for key, rows in by_episode.items():
        episode, goal = episodes[key], truth[key]
        if not episode["expert_present"] or goal["expert_preference"] != "blue":
            continue
        previous = 0
        for row in sorted(rows, key=lambda r: int(r["step"])):
            step = int(row["step"])
            has_values = row.get("action_values") is not None  # not the copier or the baseline
            if (
                step <= int(episode["expert_steps"])
                and previous != 0
                and previous not in patches
                and has_values
            ):
                values = [
                    -np.inf if v is None else float(v) for v in json.loads(row["action_values"])
                ]
                moves = [v for d, v in enumerate(values) if d != previous and np.isfinite(v)]
                out.append(
                    {
                        "agent": row["agent"],
                        "episode_key": key,
                        "step": step,
                        "full": settings.steps_per_episode - step + 1 <= settings.learner_horizon,
                        "false": bool(goal["false_belief"]),
                        "wait": int(row["action"]) == previous,
                        "gap": values[previous] - max(moves),
                    }
                )
            previous = int(row["position"])
    return out


def _blue_episodes(folder: str | Path) -> dict[tuple[str, bool], int]:
    """{(agent, expert's initial belief false?): blue-expert expert-present episodes}."""
    truth = {
        (r["run_id"], r["episode"]): r
        for r in parse_rows(read_table(folder, "evaluator"))
        if r.get("step") is None
    }
    counts: dict[tuple[str, bool], int] = defaultdict(int)
    for r in parse_rows(read_table(folder, "episodes")):
        goal = truth[(r["run_id"], r["episode"])]
        if r["expert_present"] and goal["expert_preference"] == "blue":
            counts[(r["agent"], bool(goal["false_belief"]))] += 1
    return counts


def in_arm_wait_counts(folder: str | Path) -> list[Record]:
    """Saved in-arm waits per blue-expert episode (expert present) by look-ahead coverage.

    Per agent and expert's initial belief ("true", "false", "all"): ``waits_short`` and
    ``waits_full`` are waits per episode at steps where the look-ahead is shorter than the rest of
    the episode, and where it covers it. ``gap_*`` is the saved value of waiting minus the best
    move at those waits (median and the 10% and 90% quantiles for the short band, median for the
    full band); ``tie_share_short`` is the share of short-band waits with a gap below ``TIE``.
    """
    waits = [r for r in _in_arm_waits(folder) if r["wait"]]
    episodes = _blue_episodes(folder)
    out: list[Record] = []
    for agent in sorted({a for a, _ in episodes}):
        for belief, false in (*BELIEFS, ("all", None)):
            n = sum(c for (a, f), c in episodes.items() if a == agent and false in (None, f))
            if not n:
                continue
            mine = [r for r in waits if r["agent"] == agent and false in (None, r["false"])]
            short = [float(r["gap"]) for r in mine if not r["full"]]
            full = [float(r["gap"]) for r in mine if r["full"]]
            out.append(
                {
                    "agent": agent,
                    "expert_belief": belief,
                    "episodes": n,
                    "waits_short": len(short) / n,
                    "waits_full": len(full) / n,
                    "gap_short_median": float(np.median(short)) if short else None,
                    "gap_short_p10": float(np.quantile(short, 0.1)) if short else None,
                    "gap_short_p90": float(np.quantile(short, 0.9)) if short else None,
                    "gap_full_median": float(np.median(full)) if full else None,
                    "tie_share_short": _mean([float(g < TIE) for g in short]),
                }
            )
    return out


def in_arm_wait_steps(folder: str | Path) -> list[Record]:
    """Saved in-arm waits per agent, expert's initial belief ("true", "false") and step: the
    count and the count per blue-expert episode."""
    waits = [r for r in _in_arm_waits(folder) if r["wait"]]
    episodes = _blue_episodes(folder)
    out: list[Record] = []
    for agent in sorted({a for a, _ in episodes}):
        for belief, false in BELIEFS:
            n = episodes.get((agent, false), 0)
            counts: dict[int, int] = defaultdict(int)
            for r in waits:
                if r["agent"] == agent and r["false"] == false:
                    counts[int(r["step"])] += 1
            out.extend(
                {
                    "agent": agent,
                    "expert_belief": belief,
                    "step": step,
                    "waits": count,
                    "waits_per_episode": count / n if n else None,
                }
                for step, count in sorted(counts.items())
            )
    return out


def horizon_contrasts(folder: str | Path) -> list[Record]:
    """Step-1 wait minus best move per agent, expert goal, weights and look-ahead.

    The states are quantile picks of one goal (``states``: how many; ``distinct_p_red``: how many
    different kept probabilities); the mean is over them. ``wait_wins``: the share with wait
    minus move above ``TIE``. ``saved_max_abs_diff`` (loop look-ahead, the agent's own weights):
    largest difference from the saved root values.
    """
    rows = parse_rows(read_table(folder, "decisions"))
    groups: dict[tuple[Any, ...], list[Record]] = defaultdict(list)
    for r in rows:
        groups[
            (r["agent"], r["expert_goal"], float(r["alpha"]), float(r["beta"]), r["horizon"])
        ].append(r)
    out: list[Record] = []
    for (agent, goal, alpha, beta, horizon), group in sorted(groups.items()):
        diffs = [
            float(r["saved_max_abs_diff"]) for r in group if r["saved_max_abs_diff"] is not None
        ]
        out.append(
            {
                "agent": agent,
                "expert_goal": goal,
                "alpha": alpha,
                "beta": beta,
                "horizon": horizon,
                "states": len(group),
                "distinct_p_red": len({r["p_red_start"] for r in group}),
                "wait": float(np.mean([r["wait"] for r in group])),
                "best_move": float(np.mean([r["best_move"] for r in group])),
                "wait_minus_move": float(np.mean([r["wait_minus_move"] for r in group])),
                "wait_wins": float(np.mean([r["wait_minus_move"] > TIE for r in group])),
                "saved_max_abs_diff": max(diffs) if diffs else None,
            }
        )
    return out


def _cell(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"


def write_probe(folder: str | Path) -> Path:
    """analysis/<probe>.csv and analysis/summary.md for a probe folder."""
    root = Path(folder)
    probe = Results(root).manifest["settings"]["probe"]["kind"]
    writers = {
        "retained": write_retained,
        "first_action": write_first_action,
        "hedging": write_hedging,
        "horizon": write_horizon,
    }
    return writers[probe](root)


def run_probe(
    probe: str,
    folder: str | Path,
    *,
    agents: Sequence[str] | None = None,
    checkpoints: Sequence[int] = RETAINED_CHECKPOINTS,
    episodes: Sequence[int] = FIRST_ACTION_EPISODES,
    steps: Sequence[int] = HEDGING_STEPS,
    per_cell: int = HEDGING_PER_CELL,
    horizons: Sequence[int] | None = None,
    weights: Sequence[tuple[float, float]] | None = None,
    quantiles: Sequence[float] = HORIZON_QUANTILES,
    late: int = HORIZON_LATE,
    workers: int = 1,
) -> tuple[Path, Path]:
    """Run one probe on a run set, then analyze it: (probe folder, its summary.md).

    Each probe reads only its own options; ``agents`` is required by all but ``retained``.
    """
    if probe == "retained":
        probed = run_retained(folder, checkpoints=tuple(checkpoints), workers=workers)
    elif not agents:
        raise ValueError(f"{probe} needs agents")
    elif probe == "first_action":
        probed = run_first_action(folder, agents, episodes=episodes, workers=workers)
    elif probe == "hedging":
        probed = run_hedging(folder, agents, steps=steps, per_cell=per_cell, workers=workers)
    elif probe == "horizon":
        probed = run_horizon(
            folder,
            agents,
            horizons=horizons,
            weights=weights,
            quantiles=quantiles,
            late=late,
            workers=workers,
        )
    else:
        raise ValueError(f"unknown probe {probe!r}")
    return probed, write_probe(probed)


def _signed(value: float | None) -> str:
    return "" if value is None else f"{value:+.4f}"


def write_hedging(folder: str | Path) -> Path:
    """analysis/hedging.csv, in_arm_waits.csv (saved-run counts of the trained folder) and
    summary.md for a hedging folder."""
    root = Path(folder)
    manifest = Results(root).manifest
    probe = manifest["settings"]["probe"]
    trained = root.parent.parent
    rows, counts = hedging_replans(root), in_arm_wait_counts(trained)
    out = root / "analysis"
    write_csv(out / "hedging.csv", rows)
    write_csv(out / "in_arm_waits.csv", counts)
    write_csv(out / "in_arm_wait_steps.csv", in_arm_wait_steps(trained))
    agents = set(probe["agents"])
    lines = [
        f"# Hedging: {manifest['config']}",
        "",
        f"Trained folder: {probe['trained_folder']} (fingerprint {probe['trained_sha256'][:12]}). "
        f"This folder's fingerprint: {manifest['source_sha256'][:12]}. Sampled in-arm waits of "
        "blue-expert episodes, re-planned from the rebuilt belief at the loop's look-ahead and at "
        "the rest of the episode. Gap = value of waiting minus the best move; negative at the full "
        "look-ahead means a move wins.",
        "",
        "| Agent | Step | Expert belief | Decisions | Excluded | Look-ahead | Wait wins (loop) | "
        "Move wins (full) | Gap, full: mean [min, max] |",
        "| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |",
        *(
            f"| {r['agent']} | {r['step']} | {r['expert_belief']} | {r['decisions']} | "
            f"{r['excluded_rebuild']} | {r['loop_horizon']} to {r['full_horizon']} | "
            f"{r['wait_wins_loop']} | {r['move_wins_full']} | {_signed(r['mean_gap_full'])} "
            f"[{_signed(r['min_gap_full'])}, {_signed(r['max_gap_full'])}] |"
            for r in rows
        ),
        "",
        "Saved in-arm waits per blue-expert episode of the trained folder, by look-ahead coverage "
        "(steps where the look-ahead is shorter than the rest of the episode, and where it "
        "covers it).",
        "",
        "| Agent | Expert belief | Episodes | Waits, short | Waits, full | Gap short: median "
        "[10%, 90%] | Gap full: median |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
        *(
            f"| {r['agent']} | {r['expert_belief']} | {r['episodes']} | {r['waits_short']:.2f} | "
            f"{r['waits_full']:.2f} | {_signed(r['gap_short_median'])} "
            f"[{_signed(r['gap_short_p10'])}, {_signed(r['gap_short_p90'])}] | "
            f"{_signed(r['gap_full_median'])} |"
            for r in counts
            if r["agent"] in agents
        ),
        "",
    ]
    path = out / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_horizon(folder: str | Path) -> Path:
    """analysis/horizon.csv and analysis/summary.md for a horizon folder."""
    root = Path(folder)
    manifest = Results(root).manifest
    probe = manifest["settings"]["probe"]
    rows = horizon_contrasts(root)
    out = root / "analysis"
    write_csv(out / "horizon.csv", rows)
    lines = [
        f"# Horizon: {manifest['config']}",
        "",
        f"Trained folder: {probe['trained_folder']} (fingerprint {probe['trained_sha256'][:12]}). "
        f"This folder's fingerprint: {manifest['source_sha256'][:12]}. Step-1 decisions of late "
        "expert-present episodes at quantiles of the kept P(expert prefers red) within each "
        "expert goal. Wait minus move: value of staying at the hub minus the best move; positive "
        "means the planner waits. Values at different look-aheads sum different numbers of steps: "
        "compare the sign and size of the difference, not the levels.",
        "",
        "| Agent | Expert goal | Alpha | Beta | Look-ahead | States | Wait | Best move | "
        "Wait − move | Wait wins | Saved check |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        *(
            f"| {r['agent']} | {r['expert_goal']} | {r['alpha']:g} | {r['beta']:g} | "
            f"{r['horizon']} | {r['states']} | {r['wait']:.4f} | {r['best_move']:.4f} | "
            f"{r['wait_minus_move']:+.4f} | {r['wait_wins']:.2f} | "
            f"{'' if r['saved_max_abs_diff'] is None else format(r['saved_max_abs_diff'], '.1e')} |"
            for r in rows
        ),
        "",
    ]
    path = out / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_first_action(folder: str | Path) -> Path:
    root = Path(folder)
    manifest = Results(root).manifest
    probe = manifest["settings"]["probe"]
    rows = first_action_contrasts(root)
    out = root / "analysis"
    write_csv(out / "first_action.csv", rows)
    lines = [
        f"# Forced first action (E5): {manifest['config']}",
        "",
        f"Trained folder: {probe['trained_folder']} (fingerprint {probe['trained_sha256'][:12]}). "
        f"This folder's fingerprint: {manifest['source_sha256'][:12]}. Per run means over the "
        "chosen expert-present episodes; move minus wait and the value of the learner's choice "
        "(its arm minus the other) with 95% bootstrap intervals over runs.",
        "",
        "| Agent | Episodes | Runs | Pairs | Wait rate | U(wait) | U(move) | Move − wait | "
        "Move pays | Choice value | Mismatches |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |",
        *(
            f"| {r['agent']} | {r['episodes']} | {r['runs']} | {r['episode_pairs']} | "
            f"{r['wait_rate']:.3f} | {r['utility_wait']:.3f} | {r['utility_move']:.3f} | "
            f"{r['move_minus_wait_mean']:+.3f} [{r['move_minus_wait_lower']:+.3f}, "
            f"{r['move_minus_wait_upper']:+.3f}] | {r['move_pays_share']:.3f} | "
            f"{r['choice_value']:+.3f} [{r['choice_lower']:+.3f}, {r['choice_upper']:+.3f}] | "
            f"{r['reproduction_mismatches']} |"
            for r in rows
        ),
        "",
    ]
    path = out / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_retained(folder: str | Path) -> Path:
    """analysis/retained.csv and analysis/summary.md for a retained-versus-reset folder."""
    root = Path(folder)
    manifest = Results(root).manifest
    probe = manifest["settings"]["probe"]
    rows = retained_contrasts(root)
    out = root / "analysis"
    write_csv(out / "retained.csv", rows)
    lines = [
        f"# Retained versus reset (E7, exploratory): {manifest['config']}",
        "",
        f"Trained folder: {probe['trained_folder']} (fingerprint "
        f"{probe['trained_sha256'][:12]}). This folder's fingerprint: "
        f"{manifest['source_sha256'][:12]}. Retained minus reset, mean of per-run paired "
        "differences with a 95% bootstrap interval. Every checkpoint replays the same "
        "evaluation episodes, so checkpoint rows are correlated, not independent.",
        "",
        "| Agent | Checkpoint | Metric | Mean kept P(red) | Runs | Mean | 95% interval |",
        "| --- | ---: | --- | ---: | ---: | ---: | --- |",
        *(
            f"| {r['agent']} | {r['checkpoint']} | {r['metric']} | "
            f"{_cell(r['mean_kept_p_expert_red'])} | {r['runs']} | {_cell(r['mean'])} | "
            + ("" if r["mean"] is None else f"[{r['lower']:.4f}, {r['upper']:.4f}]")
            + " |"
            for r in rows
        ),
        "",
    ]
    path = out / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    (out / "manifest.json").write_text(
        json.dumps(
            {"inputs": [str(root / "runs")], "source_sha256": manifest["source_sha256"]},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path
