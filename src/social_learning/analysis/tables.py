"""The results by part of the paper, as rows of numbers. No verdicts.

A row is ``part, quantity, group, estimate, lower, upper, runs, config``. ``group`` says which
episodes and which learner (``agent=full,expert=other_food``); ``agent=a-b`` is a paired
difference. Shares and beliefs are in percent (their differences in percentage points); steps,
distances, information (nats) and log scores are as saved. Contrasts with *solitary* take it from
``foraging``, except where a config runs its own. The part of a config, its learner whose
assumptions are true and what each learner assumes come from its saved ``config.toml``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import pandas as pd

from social_learning.analysis.stats import (
    Estimate,
    between,
    intervals,
    matching,
    paired,
    per_run,
)
from social_learning.env import BLUE, MAPS, NO_PATCH, RED
from social_learning.episodes import expert_kind

Row = dict[str, Any]
COLUMNS = ("part", "quantity", "group", "estimate", "lower", "upper", "runs", "config")
MAIN = "foraging"
"""The main config of part 2. It supplies *solitary* to the configs that have none."""
TRUTH = ("expert_type", "expert_cue_right")
PERCENT = ("survived", "red_", "moves_right", "want_right", "true_", "cue_right", "belief_")
PERCENT_ALSO = (
    "stayed",
    "expert_survived",
    "expert_first_cued",
    "eaten_by_step",
    "different_directions",
)
BELIEFS = ("true_map", "true_want", "true_cue", "cue_right", "red_at_blue")
BY_CHECK = ("survived_first_check", "survived_later")
FORAGING = (
    "survived",
    *BY_CHECK,
    "steps",
    *(f"{name}_{when}" for name in BELIEFS for when in ("before", "end")),
    "log_true_map_before",
    "log_true_map_end",
    "log_score",
)
WATCHING = ("moves_right", "moves_log_score", "want_right", "true_want")
SURPRISE = ("moves_log_score_3", "moves_log_score_end", "map_bits_3", "map_bits_end")
OUTCOMES = ("survived", "steps")
BY_EPISODE = ("survived", "true_map_before", "true_want_before")
EXPERT_TYPES = ("all", "same_food", "other_food")
CUE_STATES = ("all", "right", "wrong")


@dataclass(frozen=True)
class Run:
    """One config's saved results. ``episodes`` carries the truth columns ``TRUTH``."""

    name: str
    episodes: pd.DataFrame
    truth: pd.DataFrame
    settings: Mapping[str, Any]
    steps: pd.DataFrame | None = None
    derived: Mapping[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def part(self) -> str:
        return str(self.settings["analysis"]["part"])

    @property
    def right(self) -> str:
        """The learner whose assumptions are true. Beside an expert that follows a rule nobody's
        are, and it is only the learner the others are compared with."""
        return str(self.settings["analysis"]["right"])


# ---- Saved results ----


def truth_columns(evaluator: pd.DataFrame) -> pd.DataFrame:
    """Add who the expert was: ``expert_type`` and ``expert_cue_right`` ("none" without a cue)."""
    truth = evaluator.copy()
    truth["expert_type"] = truth["expert_wants"].map({RED: "same_food", BLUE: "other_food"})
    right = truth["expert_cue"] == truth["contents"]
    state = right.map({True: "right", False: "wrong"})
    truth["expert_cue_right"] = state.where(truth["expert_cue"].notna(), "none")
    return truth


def with_truth(episodes: pd.DataFrame, evaluator: pd.DataFrame) -> pd.DataFrame:
    """Each row with the truth of its episode (of its new world, in choosing)."""
    truth = truth_columns(evaluator)
    keys = [key for key in ("seed", "episode") if key in evaluator.columns]
    joined = episodes.merge(truth[[*keys, *TRUTH]], on=keys, how="left", validate="many_to_one")
    if joined["expert_type"].isna().any():
        raise ValueError("some episodes have no evaluator row")
    return joined


def with_checks(episodes: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    """Split ``survived`` by the learner's own checks.

    ``survived_first_check``: it survived, and its food was in the first patch it saw.
    ``survived_later``: it survived after a first patch without its food. The two add up to
    ``survived``. ``first_missed``: the first patch it saw was not its food.
    """
    keys = ["agent", "seed", "episode"]
    seen = steps[steps["patch"] != NO_PATCH].sort_values("step", kind="stable")
    first = seen.drop_duplicates(keys)[[*keys, "patch"]].rename(columns={"patch": "first_patch"})
    joined = episodes.merge(first, on=keys, how="left", validate="one_to_one")
    found = joined["first_patch"] == RED
    joined["survived_first_check"] = joined["survived"] * found
    joined["survived_later"] = joined["survived"] * ~found
    joined["first_missed"] = (joined["first_patch"].notna() & ~found).astype(int)
    return joined.drop(columns="first_patch")


# ---- Selecting and measuring ----


def agent_rows(episodes: pd.DataFrame, agent: str) -> pd.DataFrame:
    rows = episodes[episodes["agent"] == agent]
    if rows.empty:
        raise ValueError(f"no rows for agent {agent}")
    return rows


def subset(rows: pd.DataFrame, **wanted: object) -> pd.DataFrame:
    """Rows matching every value; ``"all"`` keeps everything."""
    for column, value in wanted.items():
        if value != "all":
            rows = rows[rows[column] == value]
    return rows


def expert_cells() -> list[dict[str, object]]:
    """Every expert type by every state of its cue, as ``subset`` and ``as_group`` take them."""
    return [
        {"expert_type": expert, "expert_cue_right": state}
        for expert in EXPERT_TYPES
        for state in CUE_STATES
    ]


def in_percent(column: str) -> float:
    return 100.0 if column.startswith(PERCENT) or column in PERCENT_ALSO else 1.0


def as_group(**labels: object) -> str:
    short = {"expert_type": "expert", "expert_cue_right": "expert_cue"}
    return ",".join(f"{short.get(name, name)}={value}" for name, value in labels.items())


def as_row(part: str, config: str, quantity: str, group: str, value: Estimate) -> Row:
    values = (part, quantity, group, value.estimate, value.lower, value.upper, value.runs)
    return dict(zip(COLUMNS, (*values, config)))


def run_rows(part: str, config: str, group: str, runs: Mapping[str, pd.Series]) -> list[Row]:
    """One row per quantity from one value per run; all series hold the same runs."""
    if not runs:
        return []
    values = pd.concat([series * in_percent(name) for name, series in runs.items()], axis=1)
    estimates = intervals(values.to_numpy(dtype=float))
    return [as_row(part, config, name, group, e) for name, e in zip(runs, estimates)]


def levels(
    part: str, config: str, group: str, rows: pd.DataFrame, columns: Sequence[str]
) -> list[Row]:
    """Means over runs. A column a learner never has is left out."""
    if rows.empty:
        return []
    had = [name for name in columns if name in rows.columns and rows[name].notna().any()]
    return run_rows(part, config, group, {name: per_run(rows, name) for name in had})


def contrasts(
    part: str,
    config: str,
    group: str,
    treatment: pd.DataFrame,
    control: pd.DataFrame,
    columns: Sequence[str],
) -> list[Row]:
    """Paired differences, for the columns both learners have."""
    if treatment.empty and control.empty:
        return []
    had = [
        name
        for name in columns
        if name in treatment.columns
        and treatment[name].notna().any()
        and control[name].notna().any()
    ]
    differences = {name: paired(treatment, control, name) for name in had}
    return run_rows(part, config, group, differences)


def solitary_for(foraging: Run, rows: pd.DataFrame) -> pd.DataFrame:
    """*Alone* from ``foraging`` on the episodes of ``rows``."""
    return matching(agent_rows(foraging.episodes, "solitary"), rows, ["seed", "episode"])


# ---- Part 1: watching ----


def part_1(watching: Run) -> list[Row]:
    """Predicting the expert's moves and reading what it wants, on a known map."""
    out = []
    episodes = watching.episodes
    for state in CUE_STATES:
        chosen = subset(episodes, expert_cue_right=state)
        for agent in episodes["agent"].unique():
            rows = subset(chosen, agent=agent)
            group = as_group(agent=agent, expert_cue=state)
            out += levels(watching.part, watching.name, group, rows, WATCHING)
            if agent != watching.right:
                group = as_group(agent=f"{watching.right}-{agent}", expert_cue=state)
                treatment = subset(chosen, agent=watching.right)
                out += contrasts(watching.part, watching.name, group, treatment, rows, WATCHING)
    return out + _gap_by_expert_cue(watching)


def _gap_by_expert_cue(watching: Run) -> list[Row]:
    """How much larger the right learner's advantage is when the expert's cue is wrong."""
    out: list[Row] = []
    right = watching.right
    full = subset(watching.episodes, agent=right)
    if full["expert_cue_right"].nunique() < 2:
        return out
    for other in watching.episodes["agent"].unique():
        if other == right:
            continue
        rows = subset(watching.episodes, agent=other)
        wrong_gap, right_gap = (
            paired(
                subset(full, expert_cue_right=state),
                subset(rows, expert_cue_right=state),
                "moves_right",
            )
            * 100.0
            for state in ("wrong", "right")
        )
        group = as_group(agent=f"{right}-{other}", expert_cue="wrong-right")
        value = between(wrong_gap, right_gap)
        out.append(as_row(watching.part, watching.name, "moves_right", group, value))
    return out


# ---- Part 2: foraging ----


def part_2(foraging: Run) -> list[Row]:
    """The table of learners, then the contrasts, the expert and the same-records comparison."""
    if foraging.steps is not None:
        episodes = with_checks(foraging.episodes, foraging.steps)
        foraging = replace(foraging, episodes=episodes)
    return [
        *_learner_table(foraging),
        *_by_episode(foraging),
        *_first_and_later(foraging),
        *_after_a_miss(foraging),
        *_eaten_by_step(foraging),
        *_full_against(foraging),
        *_two_by_two(foraging),
        *expert_survival(foraging),
        *same_records_rows(foraging),
    ]


def _learner_table(foraging: Run) -> list[Row]:
    out = []
    part, name = foraging.part, foraging.name
    episodes = foraging.episodes
    solitary = agent_rows(episodes, "solitary")
    for cell in expert_cells():
        chosen, control = subset(episodes, **cell), subset(solitary, **cell)
        for agent in episodes["agent"].unique():
            rows = subset(chosen, agent=agent)
            group = as_group(agent=agent, **cell)
            out += levels(part, name, group, rows, FORAGING)
            if agent != "solitary":
                group = as_group(agent=f"{agent}-solitary", **cell)
                out += contrasts(part, name, group, rows, control, (*OUTCOMES, *BY_CHECK))
    return out


def _by_episode(foraging: Run) -> list[Row]:
    out = []
    episodes = foraging.episodes
    for agent in episodes["agent"].unique():
        for expert in EXPERT_TYPES:
            for number in sorted(episodes["episode"].unique()):
                rows = subset(episodes, agent=agent, expert_type=expert, episode=number)
                group = as_group(agent=agent, expert_type=expert, episode=number)
                out += levels(foraging.part, foraging.name, group, rows, BY_EPISODE)
    return out


def _first_and_later(foraging: Run) -> list[Row]:
    """*Full*'s gain over *solitary* in the first episode, in the later ones, and the change."""
    out = []
    for expert in EXPERT_TYPES:
        rows = subset(foraging.episodes, expert_type=expert)
        first, later = rows[rows["episode"] == 1], rows[rows["episode"] > 1]
        if later.empty:
            continue
        gains = {}
        for name in ("survived", *BY_CHECK):
            if name not in rows.columns:
                continue
            gain = {
                span: paired(agent_rows(cell, foraging.right), agent_rows(cell, "solitary"), name)
                for span, cell in (("first", first), ("later", later))
            }
            gains[name] = {**gain, "later-first": gain["later"] - gain["first"]}
        for span in ("first", "later", "later-first"):
            group = as_group(agent=f"{foraging.right}-solitary", expert_type=expert, episodes=span)
            values = {name: gain[span] for name, gain in gains.items()}
            out += run_rows(foraging.part, foraging.name, group, values)
    return out


def _after_a_miss(foraging: Run) -> list[Row]:
    """How often the learner survives once the first patch was not its food.

    Descriptive: the learners miss on different episodes, so their difference is not a paired one.
    """
    if "first_missed" not in foraging.episodes.columns:
        return []
    missed = subset(foraging.episodes, first_missed=1).assign(
        survived_after_miss=lambda rows: rows["survived"]
    )
    out = []
    for agent in missed["agent"].unique():
        for expert in EXPERT_TYPES:
            rows = subset(missed, agent=agent, expert_type=expert)
            group = as_group(agent=agent, expert_type=expert)
            out += levels(foraging.part, foraging.name, group, rows, ("survived_after_miss",))
    return out


def _eaten_by_step(foraging: Run) -> list[Row]:
    """The share of episodes in which the learner has eaten its food by each step."""
    out = []
    episodes = foraging.episodes
    for agent in episodes["agent"].unique():
        rows = subset(episodes, agent=agent)
        for step in range(1, foraging.settings["run"]["steps_per_episode"] + 1):
            eaten = (rows["survived"] == 1) & (rows["steps"] <= step)
            group = as_group(agent=agent, step=step)
            cell = rows.assign(eaten_by_step=eaten.astype(int))
            out += levels(foraging.part, foraging.name, group, cell, ("eaten_by_step",))
    return out


def _two_by_two(foraging: Run) -> list[Row]:
    """Whether the gains from inferring the preference and the expert's cue add up."""
    out = []
    names = ("full", "true_belief", "egocentric", "egocentric_true_belief")
    for expert in EXPERT_TYPES:
        chosen = subset(foraging.episodes, expert_type=expert)
        if chosen.empty:
            continue
        full, knows, wants, both = (agent_rows(chosen, name) for name in names)
        interaction = paired(full, knows, "survived") - paired(wants, both, "survived")
        group = as_group(agent="interaction", expert_type=expert)
        out += run_rows(foraging.part, foraging.name, group, {"survived": interaction})
    return out


def _full_against(foraging: Run) -> list[Row]:
    """*Full* against every other learner that watches, by expert and by episode."""
    out = []
    episodes = foraging.episodes
    right = foraging.right
    cells = expert_cells()
    cells += [{"episode": number} for number in sorted(episodes["episode"].unique())]
    pairs = [
        (right, other) for other in episodes["agent"].unique() if other not in (right, "solitary")
    ]
    pairs += [("no_look_ahead", "reaction")]
    for agent, other in pairs:
        for cell in cells:
            chosen = subset(episodes, **cell)
            group = as_group(agent=f"{agent}-{other}", **cell)
            treatment, control = subset(chosen, agent=agent), subset(chosen, agent=other)
            out += contrasts(foraging.part, foraging.name, group, treatment, control, FORAGING)
    return out


def expert_survival(run: Run) -> list[Row]:
    """How often the expert itself ate its food in time."""
    out = []
    truth = run.truth
    cells = expert_cells()
    cells += [
        {"expert_type": expert, "episode": number}
        for expert in EXPERT_TYPES
        for number in sorted(truth["episode"].unique())
    ]
    for cell in cells:
        group = as_group(agent="expert", **cell)
        rows = subset(truth, **cell)
        out += levels(run.part, run.name, group, rows, ("expert_survived",))
    return out


def first_cued(run: Run) -> list[Row]:
    """The share of episodes in which the first patch the expert reaches is where its cue puts its
    food. An episode in which it reaches none counts as 0. No rows for an expert without a
    cue."""
    truth = run.truth
    if truth["expert_cue"].isna().all():
        return []
    first = truth["expert_first_patch"]
    there = MAPS[truth["expert_cue"].to_numpy(), first.fillna(0).astype(int).to_numpy()]
    cued = first.notna() & (there == truth["expert_wants"])
    rows = truth.assign(expert_first_cued=cued.astype(int))
    group = as_group(agent="expert")
    return levels(run.part, run.name, group, rows, ("expert_first_cued",))


def same_records_rows(foraging: Run) -> list[Row]:
    """What each explanation concludes from *full*'s records (``analysis/replays.py``)."""
    saved = foraging.derived.get("same_records")
    if saved is None:
        print(f"skipped same records: {foraging.name} has no derived/same_records.csv")
        return []
    records = with_truth(saved, foraging.truth)
    labels = ("agent", "seed", "episode", "fingerprint", "checked")
    columns = [name for name in saved.columns if name not in labels]
    out = []
    for cell in expert_cells():
        chosen = subset(records, **cell)
        for agent in records["agent"].unique():
            group = as_group(records="full", agent=agent, **cell)
            rows = subset(chosen, agent=agent)
            out += levels(foraging.part, foraging.name, group, rows, columns)
            if agent != "full":
                group = as_group(records="full", agent=f"full-{agent}", **cell)
                full = subset(chosen, agent="full")
                out += contrasts(foraging.part, foraging.name, group, full, rows, columns)
    return out


# ---- What watching alone tells ----


def has_surprise(name: str, settings: Mapping[str, Any]) -> bool:
    """Whether a config has ``surprise.csv`` and ``explanations.csv``: ``foraging``, part 4 and every config whose
    expert follows a rule."""
    return settings["episode"] == "foraging" and (
        name == MAIN or settings["analysis"]["part"] == "4" or expert_kind(settings) != "forager"
    )


def surprise_rows(run: Run) -> list[Row]:
    """How surprised each learner that only watches is and what it learns about the map
    (``analysis/replays.py``), against the learner that explains this expert best."""
    saved = run.derived.get("surprise")
    if saved is None:
        print(f"skipped surprise: {run.name} has no derived/surprise.csv")
        return []
    records = with_truth(saved, run.truth)
    reference = run.right if expert_kind(run.settings) == "forager" else "knows_rule"
    out = []
    for expert in EXPERT_TYPES:
        for wants in ("unknown", "told"):
            chosen = subset(records, expert_type=expert, wants=wants)
            for agent in records["agent"].unique():
                rows = subset(chosen, agent=agent)
                group = as_group(agent=agent, expert_type=expert, wants=wants)
                out += levels(run.part, run.name, group, rows, SURPRISE)
                if agent != reference:
                    group = as_group(agent=f"{agent}-{reference}", expert_type=expert, wants=wants)
                    best = subset(chosen, agent=reference)
                    out += contrasts(run.part, run.name, group, rows, best, SURPRISE)
    return out


def explanation_rows(run: Run) -> list[Row]:
    """By episode, for a learner that watches and weighs four explanations of the expert: its
    belief in each, and what 3 moves teach it about the map, also against the full learner."""
    weighs = run.derived.get("explanations")
    if weighs is None:
        print(f"skipped explanations: {run.name} has no derived/explanations.csv")
        return []
    columns = [name for name in weighs.columns if name.startswith("belief_")]
    saved = run.derived.get("surprise")
    out = []
    for episode in sorted(weighs["episode"].unique()):
        rows = subset(weighs, episode=episode)
        group = as_group(agent="weighs_explanations", episode=episode)
        out += levels(run.part, run.name, group, rows, (*columns, "map_bits_3"))
        if saved is not None:
            one = subset(saved, agent="full", wants="told", episode=episode)
            group = as_group(agent="weighs_explanations-full", episode=episode)
            out += contrasts(run.part, run.name, group, rows, one, ("map_bits_3",))
    return out


# ---- Part 2: wrong assumptions ----


ASSUMED = ("accuracy", "expert_horizon")
"""What a learner may assume wrongly about the expert's forager, as in an ``[[agents]]`` entry."""
ERRORS = ("survived", "true_map_end", "true_want_end")


def assumes_forager(settings: Mapping[str, Any]) -> bool:
    """Whether the learners' assumptions about the expert can be right: parts 2 and 4, beside a
    forager."""
    return settings["analysis"]["part"] in ("2", "4") and expert_kind(settings) == "forager"


def wrong_assumptions(runs: Mapping[str, Run]) -> list[Row]:
    """True against assumed cue accuracy and look-ahead, and how noticeable each error is.

    A config's cells are the learners that differ from its right one in that assumption only.
    Harm, the wrong explanation minus *solitary*, is the ``-solitary`` row of each wrong cell.
    """
    foraging = runs.get(MAIN)
    if foraging is None:
        print(f"skipped contrasts with solitary: no results for {MAIN}")
    out = []
    for run in runs.values():
        if not assumes_forager(run.settings):
            continue
        for assumed, agents in assumption_cells(run.settings).items():
            out += _assumptions(run, foraging, assumed, agents)
    return out + noticeable_rows(runs)


def assumption_cells(settings: Mapping[str, Any]) -> dict[str, dict[int, str]]:
    """``{assumption: {assumed value: learner}}`` for every assumption the config's learners vary.

    Accuracy is in percent.
    """
    horizon = settings["learner"]["horizon"]
    entries = {entry["name"]: {"expert_horizon": horizon, **entry} for entry in settings["agents"]}
    right = entries[settings["analysis"]["right"]]
    out = {}
    for assumed in ASSUMED:
        others = {k: v for k, v in right.items() if k not in ("name", assumed)}
        family = {
            _assumed_value(assumed, entry[assumed]): name
            for name, entry in entries.items()
            if assumed in entry
            and {k: v for k, v in entry.items() if k not in ("name", assumed)} == others
        }
        if len(family) > 1:
            out[assumed] = dict(sorted(family.items()))
    return out


def _assumed_value(assumed: str, value: float) -> int:
    return round(100 * value) if assumed == "accuracy" else int(value)


def _assumptions(
    run: Run, foraging: Run | None, assumed: str, agents: Mapping[int, str]
) -> list[Row]:
    """Each assumed value against *solitary*, and the cost of each wrong one."""
    out = []
    truth = _assumed_value(assumed, run.settings["expert"][assumed.removeprefix("expert_")])
    label = {"accuracy": "true", "expert_horizon": "expert_horizon"}[assumed]
    correct = agent_rows(run.episodes, run.right)
    own_solitary = run.episodes[run.episodes["agent"] == "solitary"]
    for value, agent in agents.items():
        rows = agent_rows(run.episodes, agent)
        cell = {label: truth, "assumed": value}
        group = as_group(agent=agent, **cell)
        out += levels(run.part, run.name, group, rows, ERRORS)
        if not own_solitary.empty:
            control = matching(own_solitary, rows, ["seed", "episode"])
        elif foraging is not None:
            control = solitary_for(foraging, rows)
        else:
            control = None
        if control is not None:
            group = as_group(agent=f"{agent}-solitary", **cell)
            out += contrasts(run.part, run.name, group, rows, control, OUTCOMES)
        if agent != run.right:
            group = as_group(agent=f"{run.right}-{agent}", **cell)
            out += contrasts(run.part, run.name, group, correct, rows, ERRORS)
    return out


def noticeable_rows(runs: Mapping[str, Run]) -> list[Row]:
    """How much better the right learner predicts what each learner saw than the learner did."""
    out = []
    for run in runs.values():
        if not assumes_forager(run.settings):
            continue
        saved = run.derived.get("noticeable")
        if saved is None:
            print(f"skipped noticeable: {run.name} has no derived/noticeable.csv")
            continue
        rows = saved.assign(noticeable=saved["right_log_score"] - saved["log_score"])
        for agent in rows["agent"].unique():
            group = as_group(agent=agent)
            cell = subset(rows, agent=agent)
            out += levels(run.part, run.name, group, cell, ("noticeable",))
    return out


# ---- Part 3: choosing ----


CHOOSING = ("want_right", "true_want", "survived", "steps")
WATCHERS = ("curious", "random_pick")
UNWATCHED = (
    ("never_watched", "solitary"),
    ("told_wants", "never_watched"),
    ("told_wants", "solitary"),
)
"""Pairs of learners that take no glimpses."""
OFFERS = ("food_distance", "different_directions", "wants_information", "cue_information")


def part_3(choosing: Run) -> list[Row]:
    """Foraging on a new map after choosing what to watch, then what was picked."""
    out: list[Row] = []
    part, name = choosing.part, choosing.name
    episodes = choosing.episodes
    watched = episodes[episodes["agent"].isin(WATCHERS)]
    numbers = sorted(watched["glimpses"].unique())
    for expert in EXPERT_TYPES:
        rows = subset(episodes, expert_type=expert)
        cells = {agent: subset(rows, agent=agent) for agent in episodes["agent"].unique()}

        def compare(treatment: str, control: str, glimpses: object, a: Any, b: Any) -> list[Row]:
            group = as_group(agent=f"{treatment}-{control}", expert_type=expert, glimpses=glimpses)
            return contrasts(part, name, group, a, b, CHOOSING)

        for agent, cell in cells.items():
            for glimpses in ("all", *numbers) if agent in WATCHERS else (0,):
                group = as_group(agent=agent, expert_type=expert, glimpses=glimpses)
                out += levels(part, name, group, subset(cell, glimpses=glimpses), CHOOSING)
        curious, random = (cells[agent] for agent in WATCHERS)
        for glimpses in ("all", *numbers):
            a, b = (subset(cell, glimpses=glimpses) for cell in (curious, random))
            out += compare(*WATCHERS, glimpses, a, b)
        for glimpses in numbers:
            for agent in WATCHERS:
                a = _one_per_seed(subset(cells[agent], glimpses=glimpses))
                b = _one_per_seed(cells["never_watched"])
                out += compare(agent, "never_watched", glimpses, a, b)
        for agent, control in UNWATCHED:
            a, b = (_one_per_seed(cells[learner]) for learner in (agent, control))
            out += compare(agent, control, 0, a, b)
        if {2, 3} <= set(numbers):
            a = _one_per_seed(subset(curious, glimpses=2))
            b = _one_per_seed(subset(random, glimpses=3))
            out += compare(*WATCHERS, "2-3", a, b)
    return out + _picked(choosing)


def _one_per_seed(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows of one number of glimpses, to be paired by seed with rows of another. ``paired``
    refuses a seed that has two rows."""
    return rows.drop(columns="glimpses")


def _picked(choosing: Run) -> list[Row]:
    """What the watchers picked among what they were offered (``derived/situations.csv``)."""
    saved = choosing.derived.get("situations")
    if saved is None:
        print(f"skipped what is picked: {choosing.name} has no derived/situations.csv")
        return []
    part, name = choosing.part, choosing.name
    out = []
    for glimpse in ("all", *sorted(saved["glimpse"].unique())):
        chosen = subset(saved, glimpse=glimpse)
        picked = {}
        for agent in WATCHERS:
            offered = {c: per_run(subset(chosen, agent=agent), c) for c in OFFERS}
            own = subset(chosen, agent=agent, picked=1)
            picked[agent] = {c: per_run(own, c) for c in OFFERS}
            tables = {
                "picked": picked[agent],
                "offered": offered,
                "picked-offered": {c: picked[agent][c] - offered[c] for c in OFFERS},
            }
            for offers, values in tables.items():
                group = as_group(agent=agent, offers=offers, glimpse=glimpse)
                out += run_rows(part, name, group, values)
        first, second = (picked[agent] for agent in WATCHERS)
        group = as_group(agent="-".join(WATCHERS), offers="picked", glimpse=glimpse)
        out += run_rows(part, name, group, {c: first[c] - second[c] for c in OFFERS})
    return out
