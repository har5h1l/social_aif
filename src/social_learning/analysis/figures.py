"""The paper's figures, drawn from ``paper.csv`` alone (``scripts/figures.py``).

Nothing is computed here: every point and interval is one row of the table, and a row that a
figure needs but the table lacks raises ``ValueError`` with its name. Each figure is written as
a vector PDF and a PNG, 5.5 in wide.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from matplotlib.lines import Line2D

WIDTH = 5.5
INK = "#222222"
MUTED = "#666666"
GRID = "#e4e4e4"
STYLE: dict[Any, Any] = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.3,
    "lines.markersize": 4,
    "pdf.fonttype": 42,
}


@dataclass(frozen=True)
class Learner:
    """How one learner looks in every figure, under the paper's name for it."""

    label: str
    color: str
    marker: str
    line: Literal["-", "--", ":", "-."] = "-"
    filled: bool = True


LEARNERS = {
    "full": Learner("full learner", "#2a78d6", "o"),
    "true_belief": Learner("true-belief learner", "#eb6834", "s"),
    "egocentric": Learner("egocentric learner", "#1baf7a", "^"),
    "egocentric_true_belief": Learner("egocentric true-belief learner", "#4a3aa7", "D"),
    "solitary": Learner("solitary learner", "#555555", "H", "--"),
    "frequency": Learner("frequency learner", "#c2497f", "v"),
    "mind_only": Learner("mind-only learner", "#a0368f", "P"),
    "reaction": Learner("reaction learner", "#9a3b2e", "p"),
    "no_look_ahead": Learner("full, no look-ahead", "#6da7ec", "<"),
    "no_social_curiosity": Learner("full, no social curiosity", "#7d8b1f", ">"),
    "curious": Learner("chosen situation", "#7a1f5c", "o"),
    "random_pick": Learner("random situation", "#b08900", "s"),
    "never_watched": Learner("no observation", "#777777", "d", ":"),
    "told_wants": Learner("given preference", "#222222", "*", "-."),
    "expert": Learner("the expert itself", "#999999", "", "--"),
}
KNOWS_EXPERT = Learner("learner that knows this expert", INK, "o", filled=False)
WEIGHED = (
    (Learner("1 episode", "#c9a7dd", "o"), 1),
    (Learner("2 episodes", "#9560b8", "o"), 2),
    (Learner("6 episodes", "#4f2272", "o"), 6),
)
"""The learner that weighs four explanations of the expert, by the episodes it has watched."""
TOLD_LOOK_AHEAD = Learner("full learner told the look-ahead", INK, "o", filled=False)
EXPERTS = (("all", "all experts"), ("same_food", "same food"), ("other_food", "other food"))
FOUND = "Found its food in time (%)"
ABOVE_SOLITARY = "Points above the solitary learner"

Value = tuple[float, float, float]
"""Estimate, lower and upper end of the 95% interval."""


class Numbers:
    """The rows of ``paper.csv``, by config, quantity and group."""

    def __init__(self, path: Path) -> None:
        table = pd.read_csv(path)
        keys = zip(table["config"], table["quantity"], table["group"])
        values = zip(table["estimate"], table["lower"], table["upper"])
        self.path = path
        self.rows: dict[tuple[str, str, str], Value] = dict(zip(keys, values))

    def get(self, config: str, quantity: str, group: str) -> Value:
        try:
            return self.rows[config, quantity, group]
        except KeyError:
            raise ValueError(
                f"{self.path} has no row config={config} quantity={quantity} group={group}"
            ) from None


# ---- Drawing ----


def _figure(height: float) -> Figure:
    return Figure(figsize=(WIDTH, height), layout="constrained")


def _points(
    ax: Axes,
    look: Learner,
    x: Sequence[float],
    values: Sequence[Value],
    *,
    joined: bool = True,
) -> None:
    """One learner's estimates with their intervals."""
    y = [value[0] for value in values]
    error = [[v[0] - v[1] for v in values], [v[2] - v[0] for v in values]]
    ax.errorbar(
        x,
        y,
        yerr=error,
        color=look.color,
        marker=look.marker,
        linestyle=look.line if joined else "none",
        markerfacecolor=look.color if look.filled else "white",
        elinewidth=0.8,
        capsize=0,
    )


def _dot_rows(
    ax: Axes, rows: Sequence[Sequence[tuple[Learner, Value]]], *, spacing: float = 0.22
) -> None:
    """Horizontal dot plot: one line per row, the row's estimates spread about its centre."""
    for row, marks in enumerate(rows):
        for index, (look, value) in enumerate(marks):
            ax.errorbar(
                value[0],
                row + spacing * (index - (len(marks) - 1) / 2),
                xerr=[[value[0] - value[1]], [value[2] - value[0]]],
                color=look.color,
                marker=look.marker,
                markerfacecolor=look.color if look.filled else "white",
                linestyle="none",
                elinewidth=1,
            )
    ax.grid(axis="x")


def _name_rows(ax: Axes, names: Sequence[str]) -> None:
    """Name the rows of a dot plot, the first at the top."""
    ax.set_yticks(range(len(names)), list(names))
    ax.set_ylim(len(names) - 0.5, -0.5)


def _rules(ax: Axes, rows: int) -> None:
    for row in range(rows - 1):
        ax.axhline(row + 0.5, color=GRID, linewidth=0.6)


def _zero(ax: Axes) -> None:
    ax.axvline(0, color=MUTED, linewidth=0.8)


def _handle(look: Learner, *, line: bool = True) -> Line2D:
    return Line2D(
        [],
        [],
        color=look.color,
        marker=look.marker,
        linestyle=look.line if line else "none",
        markerfacecolor=look.color if look.filled else "white",
        label=look.label,
    )


def _legend(figure: Figure, looks: Sequence[Learner], columns: int, *, line: bool = True) -> None:
    figure.legend(
        handles=[_handle(look, line=line) for look in looks],
        loc="outside upper center",
        ncols=columns,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.2,
    )


def _looks(learners: Sequence[str]) -> list[Learner]:
    return [LEARNERS[name] for name in learners]


def _end_labels(ax: Axes, x: float, ends: dict[str, float], gap: float) -> None:
    """Name each series at the right of the axes, at least ``gap`` data units apart."""
    placed: list[tuple[str, float]] = []
    for name, y in sorted(ends.items(), key=lambda item: item[1]):
        placed.append((name, max(y, placed[-1][1] + gap) if placed else y))
    shift = sum(y - ends[name] for name, y in placed) / len(placed)
    for name, y in placed:
        ax.text(x, y - shift, LEARNERS[name].label, color=LEARNERS[name].color, va="center")


def _grid_under_data(ax: Axes, start: float, end: float) -> None:
    """Horizontal grid lines and an x axis that stop where the direct labels begin, with the axis
    label and the title centred on them."""
    left, right = ax.get_xlim()
    centre = ((start + end) / 2 - left) / (right - left)
    ax.set_xlabel(ax.get_xlabel(), x=centre)
    ax.set_title(ax.get_title(), x=centre)
    low, high = ax.get_ylim()
    for tick in ax.get_yticks():
        if low <= tick <= high:
            ax.hlines(tick, start, end, color=GRID, linewidth=0.6, zorder=0)
    ax.spines["bottom"].set_bounds(start, end)


# ---- Main figures ----


def reading(numbers: Numbers) -> Figure:
    """Experiment 1: reading what the expert wants and predicting its next move."""
    learners = ("full", "true_belief", "frequency")
    figure = _figure(2.3)
    axes = figure.subplots(1, 2, sharey=True)
    panels = (
        ("want_right", "Preference identified (%)"),
        ("moves_right", "Next action predicted (%)"),
    )
    for ax, (quantity, label) in zip(axes, panels):
        for offset, agent in zip((-0.18, 0.0, 0.18), learners):
            values = [
                numbers.get("watching", quantity, f"agent={agent},expert_cue={state}")
                for state in ("right", "wrong")
            ]
            _points(ax, LEARNERS[agent], [offset, 1 + offset], values, joined=False)
        ax.set_xticks([0, 1], ["correct", "wrong"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_xlabel("Expert's cue")
        ax.set_title(label)
        ax.set_ylim(0, 103)
        ax.grid(axis="y")
    _legend(figure, _looks(learners), 3, line=False)
    return figure


def finding_food(numbers: Numbers) -> Figure:
    """Experiment 2: the share that found its food, by episode, beside the expert's own."""
    learners = ("full", "mind_only", "true_belief", "egocentric", "solitary")
    episodes = range(1, 7)
    figure = _figure(3.4)
    axes = figure.subplots(1, 3, sharey=True)
    lowest = 100.0
    for ax, (expert, title) in zip(axes, EXPERTS):
        own = [
            numbers.get(
                "foraging", "expert_survived", f"agent=expert,expert={expert},episode={episode}"
            )
            for episode in episodes
        ]
        look = LEARNERS["expert"]
        ax.plot(episodes, [v[0] for v in own], color=look.color, linestyle=look.line)
        ax.fill_between(
            episodes, [v[1] for v in own], [v[2] for v in own], color=look.color, alpha=0.18, lw=0
        )
        for index, agent in enumerate(learners):
            values = [
                numbers.get(
                    "foraging", "survived", f"agent={agent},expert={expert},episode={episode}"
                )
                for episode in episodes
            ]
            offset = 0.09 * (index - 2)
            _points(ax, LEARNERS[agent], [episode + offset for episode in episodes], values)
            lowest = min(lowest, *(v[1] for v in values))
        ax.set_title(title)
        ax.set_xticks(list(episodes))
        ax.set_xlabel("Episode")
        ax.grid(axis="y")
    axes[0].set_ylim(10 * (lowest // 10), 101)
    axes[0].set_ylabel(FOUND)
    _legend(figure, _looks((*learners, "expert")), 3)
    return figure


def _gain_by_food(figure: Figure | SubFigure, numbers: Numbers, learners: Sequence[str]) -> None:
    """Each learner's points above the solitary learner, one panel per expert's food."""
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    for ax, (expert, title) in zip(axes, EXPERTS):
        rows = [
            [
                (
                    LEARNERS[agent],
                    numbers.get(
                        "foraging",
                        "survived",
                        f"agent={agent}-solitary,expert={expert},expert_cue=all",
                    ),
                )
            ]
            for agent in learners
        ]
        _dot_rows(ax, rows)
        _zero(ax)
        ax.set_title(title)
        ax.set_xticks([-10, 0, 10, 20])
    _name_rows(axes[0], [LEARNERS[agent].label for agent in learners])
    axes[1].set_xlabel(ABOVE_SOLITARY)


def gain(numbers: Numbers) -> Figure:
    """Experiment 2: points above the solitary learner, and what the full learner adds to the
    mind-only learner."""
    figure = _figure(3.9)
    top, bottom = figure.subfigures(2, 1, height_ratios=[1.2, 1], squeeze=False)[:, 0]
    _gain_by_food(top, numbers, ("full", "mind_only", "true_belief", "egocentric"))
    cues = (
        ("all", "all episodes"),
        ("right", "expert's cue correct"),
        ("wrong", "expert's cue wrong"),
    )
    difference = Learner("full minus mind-only learner", INK, "o")
    ax = bottom.subplots()
    group = "agent=full-mind_only,expert=all,expert_cue={}"
    values = [numbers.get("foraging", "survived", group.format(state)) for state, _ in cues]
    _dot_rows(ax, [[(difference, value)] for value in values])
    for row, value in enumerate(values):
        ax.annotate(
            f"{value[0]:+.1f}".replace("-", "\N{MINUS SIGN}"),
            (value[0], row),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
        )
    _zero(ax)
    _name_rows(ax, [name for _, name in cues])
    ax.set_title("What linking mind to world adds: full learner minus mind-only learner")
    ax.set_xticks(range(-4, 13, 4))
    ax.set_xlabel("Difference in points")
    return figure


CHOOSING_PANELS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("want_right", "Expert's preference\nidentified (%)", ("told_wants", "never_watched")),
    ("survived", "Found its food\nin time (%)", ("told_wants", "never_watched", "solitary")),
)
"""Quantity, title and the learners that do not look."""
LOOKERS = ("curious", "random_pick")


def _chosen(numbers: Numbers, quantity: str, agent: str, glimpses: int) -> Value:
    return numbers.get("choosing", quantity, f"agent={agent},expert=all,glimpses={glimpses}")


def choosing(numbers: Numbers) -> Figure:
    """Experiment 3: one look, picked out of curiosity or at random."""
    learners = (*LOOKERS, "never_watched", "told_wants", "solitary")
    figure = _figure(1.9)
    axes = figure.subplots(1, 2, sharey=True)
    for ax, (quantity, title, references) in zip(axes, CHOOSING_PANELS):
        rows = []
        for agent in learners:
            marks = []
            if agent in LOOKERS or agent in references:
                value = _chosen(numbers, quantity, agent, 1 if agent in LOOKERS else 0)
                marks.append((LEARNERS[agent], value))
            rows.append(marks)
        _dot_rows(ax, rows)
        _rules(ax, len(rows))
        ax.set_title(title)
    _name_rows(axes[0], [LEARNERS[agent].label for agent in learners])
    return figure


def _weighs(episode: int) -> str:
    return f"agent=weighs_explanations,episode={episode}"


def other_experts(numbers: Numbers) -> Figure:
    """Experiment 4: beside experts that are not what the full learner takes them to be.

    Food is found by a learner that forages and has to work out what the expert wants. In the
    other panels it only watches, and is told that. The last panel is a learner that weighs four
    explanations of the expert, one of them right.
    """
    names = ("core expert", "senses its food", "ignores food", "plans 3 steps\nahead")
    full = LEARNERS["full"]
    # config, agent that knows the expert, right explanation
    experts: tuple[tuple[str, str | None, str], ...] = (
        ("foraging", None, "same_as_me"),
        ("expert_smells_food", "knows_rule", "smells_food"),
        ("expert_ignores_food", "knows_rule", "ignores_food"),
        ("expert_horizon_3", "told_look_ahead", "plans_3"),
    )
    figure = _figure(4.6)
    axes = figure.subplots(2, 2, sharey=True).ravel()
    panels = (
        ("survived", "Points above the solitary learner"),
        ("moves_log_score_3", "Log probability of first 3 actions (nats)"),
        ("map_bits_3", "Bits about the map after 3 actions"),
    )
    for ax, (quantity, title) in zip(axes, panels):
        rows: list[list[tuple[Learner, Value]]] = []
        for config, knower, _ in experts:
            group = "agent={},expert=all,wants=told"
            if quantity == "survived":  # nobody that knows a rule forages
                group = "agent={}-solitary,expert=all" + (
                    ",expert_cue=all" if config == "foraging" else ""
                )
                knower = None if knower == "knows_rule" else knower
            marks = [(full, numbers.get(config, quantity, group.format("full")))]
            if knower is not None:
                marks.append((KNOWS_EXPERT, numbers.get(config, quantity, group.format(knower))))
            rows.append(marks)
        _dot_rows(ax, rows, spacing=0.3)
        if quantity != "moves_log_score_3":
            _zero(ax)
        ax.set_title(title)
    beliefs = [
        [
            (look, numbers.get(config, f"belief_{right}", _weighs(episode)))
            for look, episode in WEIGHED
        ]
        for config, _, right in experts
    ]
    _dot_rows(axes[3], beliefs, spacing=0.24)
    axes[3].axvline(25, color=MUTED, linewidth=0.8, linestyle=":")  # equal belief in all four
    axes[3].set_xlim(20, 104)
    axes[3].set_xticks([25, 50, 75, 100])
    axes[3].set_title("Belief in the correct explanation (%)")
    for ax in axes:
        _rules(ax, len(experts))
    _name_rows(axes[0], names)
    _legend(figure, (full, KNOWS_EXPERT), 2, line=False)
    figure.legend(
        handles=[_handle(look, line=False) for look, _ in WEIGHED],
        title="Learner that considers four explanations, after",
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    return figure


# ---- Appendix figures ----


def gain_all(numbers: Numbers) -> Figure:
    """Every learner's points above the solitary learner, by the expert's food."""
    learners = (
        "full",
        "mind_only",
        "true_belief",
        "egocentric",
        "egocentric_true_belief",
        "reaction",
        "no_look_ahead",
        "no_social_curiosity",
    )
    figure = _figure(2.5)
    _gain_by_food(figure, numbers, learners)
    return figure


def wrong_accuracy(numbers: Numbers) -> Figure:
    """Points above the solitary learner by assumed accuracy of the cue, one panel per true one."""
    panels = (
        ("foraging", 70, (("full", "full", 70), ("true_belief", "true_belief", 100))),
        (
            "expert_accuracy_100",
            100,
            (("assumes_70", "full", 70), ("assumes_100", "true_belief", 100)),
        ),
    )
    figure = _figure(2.4)
    axes = figure.subplots(1, 2, sharey=True)
    for ax, (config, true, cells) in zip(axes, panels):
        for x, (agent, look, assumed) in enumerate(cells):
            group = f"agent={agent}-solitary,true={true},assumed={assumed}"
            value = numbers.get(config, "survived", group)
            shown = replace(LEARNERS[look], filled=assumed == true)
            _points(ax, shown, [x], [value], joined=False)
        ax.set_xticks(range(len(cells)), [f"{assumed}%" for _, _, assumed in cells])
        ax.set_xlim(-0.5, len(cells) - 0.5)
        ax.set_title(f"Expert's cue is correct {true}% of the time")
        ax.set_xlabel("Learner assumes")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.grid(axis="y")
    axes[0].set_ylabel(ABOVE_SOLITARY)
    _legend(
        figure,
        (
            Learner("assumption true", INK, "o"),
            Learner("assumption wrong", INK, "o", filled=False),
        ),
        2,
        line=False,
    )
    return figure


def choosing_looks(numbers: Numbers) -> Figure:
    """Reading the expert's wants and finding food, by the number of looks."""
    looks = (1, 2, 3)
    figure = _figure(2.8)
    axes = figure.subplots(1, 2)
    for ax, (quantity, title, references) in zip(axes, CHOOSING_PANELS):
        ends: dict[str, float] = {}
        drawn: list[Value] = []
        for offset, agent in zip((-0.04, 0.04), LOOKERS):
            values = [_chosen(numbers, quantity, agent, n) for n in looks]
            _points(ax, LEARNERS[agent], [n + offset for n in looks], values)
            ends[agent] = values[-1][0]
            drawn += values
        for index, agent in enumerate(references):
            value = _chosen(numbers, quantity, agent, 0)
            look = LEARNERS[agent]
            ax.hlines(value[0], 0.8, 3.2, color=look.color, linestyle=look.line, linewidth=1)
            ax.vlines(3.25 + 0.08 * index, value[1], value[2], color=look.color, linewidth=1)
            ax.plot(3.25 + 0.08 * index, value[0], color=look.color, marker=look.marker)
            ends[agent] = value[0]
            drawn.append(value)
        low = 5 * (min(v[1] for v in drawn) // 5) - 5
        high = min(103, 10 * (max(v[2] for v in drawn) // 10) + 13)
        ax.set_ylim(low, high)
        _end_labels(ax, 3.55, ends, (high - low) * 0.075)
        ax.set_xlim(0.75, 5.3)
        ax.set_xticks(list(looks))
        ax.set_xlabel("Looks")
        ax.set_title(title)
        _grid_under_data(ax, 0.75, 3.45)
    return figure


def eaten_by_step(numbers: Numbers) -> Figure:
    """The share of episodes in which the learner has eaten by each step."""
    learners = ("full", "mind_only", "true_belief", "egocentric", "solitary")
    steps = range(1, 10)
    figure = _figure(2.8)
    ax = figure.subplots()
    ends = {}
    for index, agent in enumerate(learners):
        values = [
            numbers.get("foraging", "eaten_by_step", f"agent={agent},step={step}") for step in steps
        ]
        _points(ax, LEARNERS[agent], [step + 0.06 * (index - 2) for step in steps], values)
        ends[agent] = values[-1][0]
    ax.set_ylim(-3, 100)
    ax.set_xlim(0.7, 11.8)
    ax.set_xticks(list(steps))
    ax.set_xlabel("Step of the episode")
    ax.set_ylabel("Has eaten its food (%)")
    _grid_under_data(ax, 0.7, 9.3)
    _end_labels(ax, 9.45, ends, 7.0)
    return figure


def other_experts_all(numbers: Numbers) -> Figure:
    """Every learner's points above the solitary learner beside each kind of expert."""
    learners = ("full", "true_belief", "egocentric", "no_look_ahead")
    experts = (
        ("foraging", "core expert", "agent={}-solitary,expert=all,expert_cue=all", learners),
        ("expert_smells_food", "senses its food", "agent={}-solitary,expert=all", learners),
        ("expert_ignores_food", "ignores food", "agent={}-solitary,expert=all", learners),
        ("expert_scripted", "scripted expert", "agent={}-solitary,expert=all", learners[:3]),
    )
    rows = [
        [
            (LEARNERS[agent], numbers.get(config, "survived", group.format(agent)))
            for agent in agents
        ]
        for config, _, group, agents in experts
    ]
    group = "agent={}-solitary,expert=all"
    rows.append(
        [
            (look, numbers.get("expert_horizon_3", "survived", group.format(agent)))
            for agent, look in (
                *((agent, LEARNERS[agent]) for agent in learners),
                ("told_look_ahead", TOLD_LOOK_AHEAD),
            )
        ]
    )
    figure = _figure(3.6)
    ax = figure.subplots()
    _dot_rows(ax, rows, spacing=0.19)
    _name_rows(ax, [*(name for _, name, _, _ in experts), "plans 3 steps ahead"])
    _rules(ax, len(rows))
    _zero(ax)
    ax.set_xlabel(f"{ABOVE_SOLITARY} in finding food")
    _legend(figure, (*_looks(learners), TOLD_LOOK_AHEAD), 3, line=False)
    return figure


def robustness(numbers: Numbers) -> Figure:
    """The points above the solitary learner in each supplementary config, beside the main task."""
    learners = ("full", "mind_only", "true_belief", "egocentric")
    main = "agent={}-solitary,expert=all,expert_cue=all"
    other = "agent={}-solitary,expert=all"
    configs = (
        ("foraging", "main task", main, learners),
        ("all_layouts", "all 72 layouts", other, learners),
        ("food_2", "food worth 2 nats", other, learners),
        ("food_8", "food worth 8 nats", other, learners),
        ("steps_8", "8 steps per episode", other, learners),
        ("unexplained_5pct", "5% unexplained actions", other, learners),
        (
            "learner_accuracy_70",
            "own cue correct 70%",
            "agent={}-solitary,prior=70,expert=all",
            learners[:1],
        ),
    )
    figure = _figure(3.6)
    ax = figure.subplots()
    rows = [
        [
            (LEARNERS[agent], numbers.get(config, "survived", group.format(agent)))
            for agent in agents
        ]
        for config, _, group, agents in configs
    ]
    _dot_rows(ax, rows)
    _name_rows(ax, [name for _, name, _, _ in configs])
    _rules(ax, len(rows))
    _zero(ax)
    ax.set_xlabel(f"{ABOVE_SOLITARY} in finding food")
    _legend(figure, _looks(learners), 2, line=False)
    return figure


FIGURES: tuple[Callable[[Numbers], Figure], ...] = (
    # main
    reading,
    finding_food,
    gain,
    choosing,
    other_experts,
    # appendix
    gain_all,
    wrong_accuracy,
    choosing_looks,
    eaten_by_step,
    other_experts_all,
    robustness,
)


def write_figures(paper: Path, out: Path) -> list[Path]:
    """Draw every figure from ``paper`` into ``out``; nothing is written if a row is missing."""
    numbers = Numbers(paper)
    with rc_context(STYLE):
        drawn = [(function.__name__, function(numbers)) for function in FIGURES]
        out.mkdir(parents=True, exist_ok=True)
        written = []
        for name, figure in drawn:
            for suffix in ("pdf", "png"):
                path = out / f"{name}.{suffix}"
                figure.savefig(path, dpi=250)
                written.append(path)
    return written
