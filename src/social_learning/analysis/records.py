"""Common-record prediction in world learning (E2): every explanation scored on the same records.

Live scores differ in difficulty because each learner chooses its own viewpoint. Here one
learner's permitted records (its positions, patch labels, the social symbols it received and the
declared schedule) are replayed through each explanation's filter. Each social symbol is scored
before it updates the model (prequential), and the expert-preference belief carries across
episodes as in the live learners. That learner's own replay reproduces its live score.

Evaluator-only belief check (E2): each scored row also gives the explanation's mass on hypotheses
whose expert holds the belief the real expert held after that step (``mass_on_expert_belief``,
from the evaluator's ``expert_map_mass``), so the log score's gain can be traced to recovering
what the expert believes. Learners never see this.

``count_predictor`` is the behavioral control without belief tracking: an online
Dirichlet-multinomial over the social alphabet (every node and OUT_OF_VIEW, pseudo-count 1 per
symbol) conditioned on (step, the previous social symbol of the episode, the learner's position).
It learns across the run's episodes from the same records and is scored before each update.

Map recovery (E18): every replayed row also gives the probability the filter holds on the
episode's true map (``p_true_map``), read from the evaluator table for scoring only. The filter
``aif_baseline`` is the world baseline learner's own-evidence model: a fresh belief each episode,
treated as expert-absent at every step, so it never conditions on a social symbol. Its rows carry
no expert score.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from social_learning.analysis.stats import paired_contrast
from social_learning.analysis.tables import (
    Record,
    load_episodes,
    load_steps,
    realization,
    write_csv,
)
from social_learning.envs.foraging import ABSENT, MAPS, OUT_OF_VIEW
from social_learning.loop import world_settings
from social_learning.models import world
from social_learning.runs import Results, read_table

EXPLANATIONS = ("preference_equal", "preference_inferred", "true_belief")
PREDICTOR = "count_predictor"
OWN_EVIDENCE = "aif_baseline"  # the learner's own evidence only (never conditions on the expert)
START = "START"  # the previous symbol at an episode's first step


def _as_symbol(value: Any) -> int | str:
    return int(value) if isinstance(value, (int, float)) else str(value)


def count_context(row: Record, previous: int | str) -> tuple[Any, ...]:
    """The count predictor's context: step, previous social symbol, learner position."""
    return (int(row["step"]), previous, int(row["position"]))


def count_scores(
    episodes: Sequence[Sequence[Record]],
    alphabet: Sequence[int | str],
    context: Callable[[Record, int | str], tuple[Any, ...]] = count_context,
) -> list[float]:
    """Prequential log scores of one run's present-step social symbols, in record order.

    ``episodes``: the run's episodes in order, each its present-step records in step order.
    P(symbol | context) = (n(context, symbol) + 1) / (n(context) + len(alphabet)), counts taken
    before the symbol is added. A symbol outside the alphabet raises.
    """
    index = {symbol: i for i, symbol in enumerate(alphabet)}
    counts: dict[tuple[Any, ...], NDArray[np.float64]] = {}
    scores = []
    for rows in episodes:
        previous: int | str = START
        for row in rows:
            symbol = _as_symbol(row["expert_observation"])
            table = counts.setdefault(context(row, previous), np.zeros(len(alphabet)))
            scores.append(float(np.log((table[index[symbol]] + 1.0) / (table.sum() + len(table)))))
            table[index[symbol]] += 1.0
            previous = symbol
    return scores


def replay(
    folder: str | Path,
    agent: str = "preference_inferred",
    models: Sequence[str] = (*EXPLANATIONS, PREDICTOR),
) -> list[Record]:
    """One row per (run, episode, step, model) with a scored social symbol."""
    settings = world_settings(Results(Path(folder)).manifest["settings"])
    law = settings.law()
    steps = [row for row in load_steps(folder) if row["agent"] == agent]
    by_episode: dict[tuple[str, int], list[Record]] = defaultdict(list)
    for row in steps:
        by_episode[(row["run_id"], int(row["episode"]))].append(row)
    expert_steps = {
        (row["run_id"], int(row["episode"])): int(row["expert_steps"])
        for row in load_episodes(folder)
        if row["agent"] == agent
    }
    held = {
        (row["run_id"], int(row["episode"]), int(row["step"])): tuple(
            json.loads(row["expert_map_mass"])
        )
        for row in read_table(folder, "evaluator")
        if row["agent"] == agent and row["step"] and row["expert_map_mass"]
    }
    true_map = {
        (row["run_id"], int(row["episode"])): MAPS.index(tuple(json.loads(row["map"])))
        for row in read_table(folder, "evaluator")
        if row["agent"] == agent and row["map"]
    }
    out: list[Record] = []
    if PREDICTOR in models:
        out.extend(
            _predictor_rows(by_episode, expert_steps, (*range(settings.graph.nodes), OUT_OF_VIEW))
        )
    for model in (m for m in models if m != PREDICTOR):
        own = model == OWN_EVIDENCE
        p_red: dict[str, float] = defaultdict(lambda: 1.0 if model == "preference_equal" else 0.5)
        for (run_id, episode), rows in sorted(by_episode.items()):
            belief = world.initialize_belief(
                p_red=p_red[run_id],
                cue_accuracy=settings.cue_accuracy,
                expert_knows_map=model == "true_belief",
            )
            for row in sorted(rows, key=lambda r: int(r["step"])):
                present = int(row["step"]) <= expert_steps[(run_id, episode)]
                heard = present and not own
                update = world.condition_observation(
                    settings.graph,
                    belief,
                    world.Observation(
                        str(row["local_observation"]),
                        _as_symbol(row["expert_observation"]) if heard else ABSENT,
                    ),
                    learner_position=int(row["position"]),
                    expert_law=law,
                    radius=settings.radius,
                    expert_present=heard,
                    social_noise=settings.social_noise,
                )
                belief = update.belief
                if present:
                    scored: Record = {
                        "run_id": run_id,
                        "seed": row["seed"],
                        "episode": episode,
                        "step": int(row["step"]),
                        "model": model,
                        "p_true_map": float(
                            world.map_marginal(belief)[true_map[(run_id, episode)]]
                        ),
                    }
                    if not own:
                        actual = held[(run_id, episode, int(row["step"]))]
                        scored["expert_log_evidence"] = update.social_log_evidence
                        scored["mass_on_expert_belief"] = world.mass_on_expert_belief(
                            belief, actual
                        )
                    out.append(scored)
            if model not in ("preference_equal", OWN_EVIDENCE):
                p_red[run_id] = world.expert_red_probability(belief)
    return out


def _predictor_rows(
    by_episode: Mapping[tuple[str, int], Sequence[Record]],
    expert_steps: Mapping[tuple[str, int], int],
    alphabet: Sequence[int | str],
) -> list[Record]:
    present: dict[str, list[list[Record]]] = defaultdict(list)
    for (run_id, episode), rows in sorted(by_episode.items()):
        ordered = sorted(rows, key=lambda r: int(r["step"]))
        present[run_id].append(
            [r for r in ordered if int(r["step"]) <= expert_steps[(run_id, episode)]]
        )
    out: list[Record] = []
    for run_id, episodes in present.items():
        rows = [row for episode in episodes for row in episode]
        for row, score in zip(rows, count_scores(episodes, alphabet)):
            out.append(
                {
                    "run_id": run_id,
                    "seed": row["seed"],
                    "episode": int(row["episode"]),
                    "step": int(row["step"]),
                    "model": PREDICTOR,
                    "expert_log_evidence": score,
                }
            )
    return out


def common_record_means(rows: Sequence[Record]) -> dict[str, dict[str, float]]:
    """{model: {seed: mean log score over the learner's present-step records}}."""
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if "expert_log_evidence" in row:
            values[row["model"]][str(row["seed"])].append(float(row["expert_log_evidence"]))
    return {m: {s: float(np.mean(v)) for s, v in seeds.items()} for m, seeds in values.items()}


def write_common_records(folder: str | Path, agent: str = "preference_inferred") -> Path | None:
    """analysis/common_records.csv: each explanation minus the agent, paired by seed."""
    root = Path(folder)
    agents = {str(a["name"]) for a in Results(root).manifest["settings"]["agents"]}
    if realization(root) != "world_learning" or agent not in agents:
        return None
    means = common_record_means(replay(root, agent))
    rows = []
    for model in means:
        if model == agent:
            continue
        shared = sorted(set(means[model]) & set(means[agent]))
        row: Record = {
            "treatment": agent,
            "control": model,
            "records": agent,
            "pairs": len(shared),
        }
        if shared:
            row.update(
                paired_contrast(
                    {s: means[agent][s] for s in shared}, {s: means[model][s] for s in shared}
                )
            )
        rows.append(row)
    path = root / "analysis" / "common_records.csv"
    write_csv(path, rows)
    return path


def pooled_count_scores(
    folder: str | Path,
    agent: str = "preference_inferred",
    weight: float = 20.0,
    context: Callable[[Record, int | str], tuple[Any, ...]] = count_context,
) -> list[Record]:
    """Prequential log scores of a pooled count predictor, one row per scored step.

    For run r, P(symbol | context) = (N_other + weight n_own + 1) / (sum + len(alphabet)): counts
    from the other runs' records (all of them, fixed) plus r's own earlier records with weight
    ``weight``, each symbol scored before it is added. The defaults are the predictor chosen on its
    own score (context step, previous symbol, position; weight 20) before any explanation was
    compared. Rows carry ``model = "pooled_counts"`` and ``expert_log_evidence``.
    """
    settings = world_settings(Results(Path(folder)).manifest["settings"])
    alphabet = (*range(settings.graph.nodes), OUT_OF_VIEW)
    index = {symbol: i for i, symbol in enumerate(alphabet)}
    expert_steps = {
        (row["run_id"], int(row["episode"])): int(row["expert_steps"])
        for row in load_episodes(folder)
        if row["agent"] == agent
    }
    by_episode: dict[tuple[str, int], list[Record]] = defaultdict(list)
    for row in load_steps(folder):
        if row["agent"] == agent:
            by_episode[(row["run_id"], int(row["episode"]))].append(row)
    keyed: dict[str, list[tuple[Record, tuple[Any, ...], int]]] = defaultdict(list)
    for (run_id, episode), rows in sorted(by_episode.items()):
        previous: int | str = START
        for row in sorted(rows, key=lambda r: int(r["step"])):
            if int(row["step"]) > expert_steps[(run_id, episode)]:
                continue
            symbol = _as_symbol(row["expert_observation"])
            keyed[run_id].append((row, context(row, previous), index[symbol]))
            previous = symbol
    own: dict[str, dict[tuple[Any, ...], NDArray[np.float64]]] = {}
    total: dict[tuple[Any, ...], NDArray[np.float64]] = defaultdict(lambda: np.zeros(len(index)))
    for run_id, items in keyed.items():
        table: dict[tuple[Any, ...], NDArray[np.float64]] = defaultdict(
            lambda: np.zeros(len(index))
        )
        for _, key, symbol in items:
            table[key][symbol] += 1.0
        own[run_id] = table
        for key, counts in table.items():
            total[key] += counts
    out: list[Record] = []
    for run_id, items in keyed.items():
        seen: dict[tuple[Any, ...], NDArray[np.float64]] = defaultdict(lambda: np.zeros(len(index)))
        for row, key, symbol in items:
            counts = total[key] - own[run_id][key] + weight * seen[key]
            out.append(
                {
                    "run_id": run_id,
                    "seed": row["seed"],
                    "episode": int(row["episode"]),
                    "step": int(row["step"]),
                    "model": "pooled_counts",
                    "expert_log_evidence": float(
                        np.log((counts[symbol] + 1.0) / (counts.sum() + len(index)))
                    ),
                }
            )
            seen[key][symbol] += 1.0
    return out
