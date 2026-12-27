r"""Every number the paper reports (``scripts/paper.py``), and the check against printed values.

``paper.csv`` holds one row per number (``tables.COLUMNS``) and ``paper.tex`` one macro per row:
``\pn{<part>/<quantity>/<group>/<config>}`` and ``\pnci{...}`` for its interval.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from social_learning.analysis.replays import (
    explanations,
    load_derived,
    noticeable,
    same_records,
    situations,
    surprise,
)
from social_learning.analysis.stats import interval, matching, paired
from social_learning.analysis.tables import (
    COLUMNS,
    EXPERT_TYPES,
    MAIN,
    OUTCOMES,
    Row,
    Run,
    agent_rows,
    as_group,
    as_row,
    assumes_forager,
    contrasts,
    expert_survival,
    explanation_rows,
    first_cued,
    has_surprise,
    in_percent,
    levels,
    part_1,
    part_2,
    part_3,
    solitary_for,
    subset,
    surprise_rows,
    truth_columns,
    with_truth,
    wrong_assumptions,
)
from social_learning.configs import load_settings
from social_learning.env import MAPS, STAY
from social_learning.episodes import expert_kind
from social_learning.runs import load

KEY = ("part", "quantity", "group", "config")
SUPPLEMENTARY = "supplementary"


# ---- Survival: supplementary configs and part 4 ----


def beside_solitary(run: Run, foraging: Run | None) -> list[Row]:
    """A config by expert type and by whether its cue is right: each learner against *solitary*,
    and the right one against each other. A learner that has its own belief about the map also gets
    ``stayed``."""
    if _own_map(run):
        return learner_accuracy(run, foraging)
    episodes = _with_solitary(run, foraging)
    agents = list(episodes["agent"].unique())
    out = []
    cells: list[dict[str, object]] = [{"expert_type": expert} for expert in EXPERT_TYPES]
    cells += [{"expert_type": "all", "expert_cue_right": state} for state in ("right", "wrong")]
    for cell in cells:
        chosen = subset(episodes, **cell)
        rows = {agent: subset(chosen, agent=agent) for agent in agents}
        for agent in agents:
            group = as_group(agent=agent, **cell)
            out += levels(run.part, run.name, group, rows[agent], OUTCOMES)
        pairs = [
            (agent, "solitary") for agent in agents if agent != "solitary" and "solitary" in agents
        ]
        pairs += [(run.right, agent) for agent in agents if agent not in (run.right, "solitary")]
        for agent, control in pairs:
            group = as_group(agent=f"{agent}-{control}", **cell)
            out += contrasts(run.part, run.name, group, rows[agent], rows[control], OUTCOMES)
    return out


def _with_solitary(run: Run, foraging: Run | None) -> pd.DataFrame:
    """The config's episodes, with *solitary* from ``foraging`` if it runs none of its own."""
    episodes = run.episodes
    if "solitary" in set(episodes["agent"]) or foraging is None:
        return episodes
    solitary = solitary_for(foraging, episodes)
    return pd.concat([episodes, solitary], ignore_index=True)


def _own_map(run: Run) -> bool:
    """Whether the learners start with a belief about the map that says something."""
    return bool(run.settings["learner"]["accuracy"] > 1 / len(MAPS) + 1e-9)


def _accuracy(run: Run) -> int:
    return round(100 * float(run.settings["learner"]["accuracy"]))


def learner_accuracy(run: Run, foraging: Run | None) -> list[Row]:
    """The gain over *solitary* when the learner has its own belief about the map, beside the same
    at the accuracy of ``foraging``, and the change in the gain."""
    out = []
    for level in (run, foraging):
        if level is None:
            continue
        prior = _accuracy(level)
        episodes = _with_waiting(level)
        for expert in EXPERT_TYPES:
            chosen = subset(episodes, expert_type=expert)
            full, solitary = (subset(chosen, agent=a) for a in ("full", "solitary"))
            for agent, rows in (("full", full), ("solitary", solitary)):
                group = as_group(agent=agent, prior=prior, expert_type=expert)
                out += levels(SUPPLEMENTARY, level.name, group, rows, (*OUTCOMES, "stayed"))
            group = as_group(agent="full-solitary", prior=prior, expert_type=expert)
            columns = (*OUTCOMES, "stayed")
            out += contrasts(SUPPLEMENTARY, level.name, group, full, solitary, columns)
    if foraging is not None:
        out += _change_in_gain(run, foraging)
    return out


def _change_in_gain(run: Run, foraging: Run) -> list[Row]:
    """The gain over *solitary* at this accuracy minus that of ``foraging``, on the same episodes."""
    out = []
    naive = matching(foraging.episodes, run.episodes, ["seed", "episode"])
    prior = f"{_accuracy(run)}-{_accuracy(foraging)}"
    for expert in EXPERT_TYPES:
        gains = []
        for episodes in (run.episodes, naive):
            chosen = subset(episodes, expert_type=expert)
            if not chosen.empty:
                full, solitary = (agent_rows(chosen, a) for a in ("full", "solitary"))
                gains.append(paired(full, solitary, "survived") * 100.0)
        if len(gains) < 2:
            continue
        group = as_group(agent="full-solitary", prior=prior, expert_type=expert)
        value = interval(gains[0] - gains[1])
        out.append(as_row(SUPPLEMENTARY, run.name, "survived", group, value))
    return out


def _with_waiting(run: Run) -> pd.DataFrame:
    """Add ``stayed``: whether the learner stayed where it was at step 1."""
    if run.steps is None:
        raise ValueError(f"{run.name} has no steps table")
    first = run.steps[run.steps["step"] == 1]
    first = first.assign(stayed=(first["action"] == STAY).astype(int))
    keys = ["agent", "seed", "episode"]
    return run.episodes.merge(first[[*keys, "stayed"]], on=keys, validate="one_to_one")


# ---- Loading ----


def load_run(folder: Path) -> Run:
    """Read one results folder, with the derived tables it has."""
    settings = load_settings(folder)
    evaluator = load(folder, "evaluator")
    names = sorted(path.stem for path in folder.glob("derived/*.csv"))
    derived = {name: load_derived(folder, name) for name in names}
    steps = load(folder, "steps") if (folder / "steps.csv").exists() else None
    return Run(
        folder.name,
        with_truth(load(folder, "episodes"), evaluator),
        truth_columns(evaluator),
        settings,
        steps,
        derived,
    )


def find_folders(root: Path) -> dict[str, Path]:
    """Every results folder in ``root``, ``root/paper`` and ``root/supplementary``, by name."""
    found: dict[str, Path] = {}
    for parent in (root, root / "paper", root / "supplementary"):
        for manifest in sorted(parent.glob("*/manifest.json")):
            name = manifest.parent.name
            if name in found:
                raise ValueError(f"two results folders are called {name} under {root}")
            found[name] = manifest.parent
    return found


def load_runs(folders: Mapping[str, Path]) -> dict[str, Run]:
    """The runs of these folders. Paired configs must share their root seed."""
    found = {name: load_run(folder) for name, folder in folders.items()}
    seeds = {run.settings["run"]["root_seed"] for run in found.values()}
    if len(seeds) > 1:
        raise ValueError(f"the runs use different root seeds: {sorted(seeds)}")
    return found


# ---- Numbers ----


def all_tables(runs: Mapping[str, Run]) -> list[Row]:
    """Every table the results at hand allow; says what it leaves out."""
    out: list[Row] = []
    parts = {run.part for run in runs.values()}
    for part in ("1", "2", "3", "4"):
        if part not in parts:
            print(f"skipped part {part}: no results")
    for run in runs.values():
        if run.part == "1":
            out += part_1(run)
    foraging = runs.get(MAIN)
    if foraging is not None:
        out += part_2(foraging)
    for run in runs.values():
        if run.part == "3":
            out += part_3(run)
    out += wrong_assumptions(runs)
    for run in runs.values():
        out += first_cued(run)
        if run.part in ("4", SUPPLEMENTARY):
            out += beside_solitary(run, foraging)
        if run.part == "4" or expert_kind(run.settings) != "forager":
            out += expert_survival(run)
        if has_surprise(run.name, run.settings):
            out += surprise_rows(run)
            out += explanation_rows(run)
    return out


def macro_name(row: Row) -> str:
    return "/".join(str(row[key]) for key in KEY)


def _decimals(row: Row) -> int:
    return 1 if in_percent(str(row["quantity"])) == 100 else 3


def tex(rows: Sequence[Row]) -> str:
    lines = [
        "% Generated by scripts/paper.py from saved results. Do not edit.",
        "\\makeatletter",
        "\\newcommand{\\pn}[1]{\\@ifundefined{pn@#1}{\\textbf{??}}{\\@nameuse{pn@#1}}}",
        "\\newcommand{\\pnci}[1]{\\@ifundefined{pnci@#1}{\\textbf{??}}{\\@nameuse{pnci@#1}}}",
    ]
    for row in rows:
        name, places = macro_name(row), _decimals(row)
        value, lower, upper = (f"{row[key]:.{places}f}" for key in ("estimate", "lower", "upper"))
        lines.append(f"\\@namedef{{pn@{name}}}{{${value}$}}")
        lines.append(f"\\@namedef{{pnci@{name}}}{{$[{lower}, {upper}]$}}")
    lines.append("\\makeatother")
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: Sequence[Row], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_paper(root: Path, out: Path, *, workers: int = 1) -> list[Row]:
    """Every table over ``root``, written under ``out``. Returns the paper rows.

    All derived tables are made first, because a run that has gained seeds leaves old ones behind.
    """
    folders = find_folders(root)
    if not folders:
        raise ValueError(f"no results folders under {root}")
    for folder in folders.values():
        derive(folder, workers=workers)
    runs = load_runs(folders)
    rows = all_tables(runs)
    write_csv(out / "paper.csv", rows, COLUMNS)
    (out / "paper.tex").write_text(tex(rows), encoding="utf-8")
    return rows


def derive(folder: Path, *, workers: int = 1) -> None:
    """Make the derived tables a config has."""
    settings = load_settings(folder)
    if settings["episode"] == "choosing":
        situations(folder, workers=workers)
    if folder.name == MAIN:
        same_records(folder, workers=workers)
    if has_surprise(folder.name, settings):
        surprise(folder, workers=workers)
        explanations(folder, workers=workers)
    if assumes_forager(settings) and settings["episode"] == "foraging":
        noticeable(folder, settings["analysis"]["right"], workers=workers)


def config_tables(root: Path, name: str) -> list[Row]:
    """The rows of one config. ``foraging`` is read too, where it supplies *solitary*."""
    folders = find_folders(root)
    if name not in folders:
        raise ValueError(f"no results for {name} under {root}")
    needed = {key: folders[key] for key in (name, MAIN) if key in folders}
    return [row for row in all_tables(load_runs(needed)) if row["config"] == name]


def check(rows: Sequence[Row], reference: Path) -> list[str]:
    """Where the rows disagree with printed values.

    The reference CSV holds ``part, quantity, group, config`` and the printed ``estimate``,
    ``lower``, ``upper`` as text, empty when not printed. A value agrees when it is within half a
    unit of the last printed decimal.
    """
    by_name = {macro_name(row): row for row in rows}
    problems = []
    with reference.open(newline="", encoding="utf-8") as handle:
        for expected in csv.DictReader(handle):
            name = macro_name(expected)
            row = by_name.get(name)
            if row is None:
                problems.append(f"{name}: not computed")
                continue
            for key in ("estimate", "lower", "upper"):
                printed = expected[key]
                if not printed:
                    continue
                places = len(printed.split(".")[1]) if "." in printed else 0
                if abs(float(row[key]) - float(printed)) > 0.5 * 10**-places + 1e-12:
                    problems.append(f"{name} {key}: {row[key]} vs printed {printed}")
    return problems
