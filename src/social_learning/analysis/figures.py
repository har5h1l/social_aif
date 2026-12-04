"""The paper's data figures, drawn from saved results only.

Fig. 4 social inference (E3, E1, E2, E18), Fig. 5 task utility (E6), Fig. 6 seeking (E5, E9, E10);
the files keep the names ``fig2_social_inference``, ``fig3_seeking`` and ``fig4_acquisition_use``.
Every band is the paper's interval (``stats``: 10,000 bootstrap draws over runs, one mean per run
first), so a band equals the matching row of ``numbers.csv``. Every learner keeps one colour, one marker and one line style in all
figures. Fig. 1 is a diagram and is not drawn here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from social_learning.analysis import paper  # noqa: E402
from social_learning.analysis.stats import paired_contrast, seed_interval  # noqa: E402
from social_learning.analysis.tables import Record  # noqa: E402

Keep = Callable[[Record], bool]
Interval = tuple[float, float, float]

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#ffffff"

# One style per learner, in a fixed order. Preference learning and world learning name the same
# role differently (dynamics_equal / preference_inferred, dynamics_given / true_belief,
# prior / aif_baseline, copier / copier); the pairs share a style key and take their legend label
# from the task's own map. Colours pass the dataviz validator on adjacent pairs; markers and line
# styles carry identity a second way.
STYLES: dict[str, dict[str, Any]] = {
    "inferred": {"color": "#2a78d6", "marker": "o", "ls": "-"},
    "true_belief": {"color": "#eb6834", "marker": "s", "ls": (0, (5, 2))},
    "baseline": {"color": "#1baf7a", "marker": "^", "ls": "-"},
    "copier": {"color": "#6250d6", "marker": "D", "ls": (0, (1, 1.5))},
}
# Legend labels: the learner names used in the manuscript.
WORLD_LABELS = {
    "inferred": "Joint inference",
    "true_belief": "Informed expert",
    "baseline": "Independent",
}
# Fig. 4d-e replay one learner's records, so the "baseline" style is the own-evidence update there,
# not an independently acting learner.
COMMON_RECORD_LABELS = {**WORLD_LABELS, "baseline": "Own evidence"}
PREFERENCE_LABELS = {"inferred": "Shared reliability", "true_belief": "Known reliability"}
ORDER = ("inferred", "true_belief", "baseline")
# Three steps of the "inferred" hue, light to dark, for the three expert cue accuracies (E10).
ACCURACY_SHADES = {0.6: "#9cc0ee", 0.8: "#2a78d6", 0.95: "#123f78"}
NEUTRAL = "#8a8985"

LINE_WIDTH = 1.4
FIGURE_WIDTH = 6.5

CHANCE = 1.0 / 3.0
CUE_ACCURACIES = (0.6, 0.8, 0.95)
WEIGHTS = (0, 1, 2)
# Dark and light grey with distinct markers for series that are not learners (budgets, beliefs,
# goals, information weights), so no learner style can be mistaken for them.
SERIES = (
    {"color": "#3d3c39", "marker": "P"},
    {"color": "#8a8985", "marker": "X"},
)
# The expert's preferred food, in the colours of the task diagrams (Fig. 1).
GOAL_STYLES = {
    "all experts": {"color": "#3d3c39", "marker": "o"},
    "red expert": {"color": "#c23b22", "marker": "P"},
    "blue expert": {"color": "#24479a", "marker": "X"},
}
MAP_SUBSETS = {"false_belief": "false", "true_belief": "true"}
WINDOWS = ((0, 10), (10, 20), (20, 30), (30, 40))


# --- Pure helpers over episode records -------------------------------------------------------


def block_keep(subset: str, low: int, high: int, also: Keep = lambda row: True) -> Keep:
    """Episodes in ``[low, high)`` that are in the (``+``-joined) subset and pass ``also``."""
    kept = paper.keep(subset)
    return lambda row: low <= int(row["episode"]) < high and kept(row) and also(row)


def as_tuple(value: Mapping[str, float]) -> Interval:
    return value["mean"], value["lower"], value["upper"]


def level_band(rows: Sequence[Record], agent: str, metric: str, kept: Keep) -> Interval:
    """Mean over runs of each run's mean, with the paper's interval."""
    return as_tuple(seed_interval(paper.seed_means(paper.of(rows, agent, kept), metric)))


def gap_band(
    rows: Sequence[Record], treatment: str, control: str, metric: str, kept: Keep
) -> Interval:
    """Treatment minus control over the same kept episodes, paired by run (as in the numbers)."""
    pair = paper.paired_means(
        paper.of(rows, treatment, kept), paper.of(rows, control, kept), metric
    )
    return as_tuple(paired_contrast(*pair))


def _curve(
    rows: Sequence[Record],
    band: Callable[[Keep], Interval],
    subset: str,
    block: int,
    also: Keep,
) -> tuple[np.ndarray, np.ndarray]:
    """Positions (block centres) and a (n, 3) array of mean, lower, upper, one row per block."""
    xs, stats = [], []
    for low in range(0, 1 + max(int(row["episode"]) for row in rows), block):
        kept = block_keep(subset, low, low + block, also)
        if any(kept(row) for row in rows):
            xs.append(low + (block - 1) / 2)
            stats.append(band(kept))
    return np.array(xs), np.array(stats)


def level_curve(
    rows: Sequence[Record],
    agent: str,
    metric: str,
    subset: str,
    block: int = 1,
    also: Keep = lambda row: True,
) -> tuple[np.ndarray, np.ndarray]:
    return _curve(rows, lambda kept: level_band(rows, agent, metric, kept), subset, block, also)


def gap_curve(
    rows: Sequence[Record],
    treatment: str,
    control: str,
    metric: str,
    subset: str,
    block: int = 1,
    also: Keep = lambda row: True,
) -> tuple[np.ndarray, np.ndarray]:
    return _curve(
        rows, lambda kept: gap_band(rows, treatment, control, metric, kept), subset, block, also
    )


def window_gaps(
    scored: Sequence[Record],
    treatment: str = "preference_inferred",
    control: str = "true_belief",
    windows: Sequence[tuple[int, int]] = WINDOWS,
) -> dict[str, list[Interval]]:
    """Per-step log score, treatment minus control, by episode window and belief of the expert.

    ``scored`` has one row per (run, episode, step) and learner (``agent``) with
    ``expert_log_evidence`` and ``truth_false_belief``.
    """
    return {
        name: [
            gap_band(scored, treatment, control, "expert_log_evidence", block_keep(subset, lo, hi))
            for lo, hi in windows
        ]
        for name, subset in (("false belief", "false_belief"), ("true belief", "true_belief"))
    }


# --- Drawing helpers --------------------------------------------------------------------------


def style_axis(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=8, loc="left", color=INK)
    ax.set_xlabel(xlabel, fontsize=7.5, color=INK_SECONDARY)
    ax.set_ylabel(ylabel, fontsize=7.5, color=INK_SECONDARY)
    ax.tick_params(labelsize=7, colors=INK_SECONDARY, length=2.5, width=0.6)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
        ax.spines[side].set_linewidth(0.6)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def reference_line(ax: Axes, y: float) -> None:
    ax.axhline(y, color=INK_SECONDARY, linewidth=0.6, zorder=1)


def draw_curve(
    ax: Axes,
    xs: np.ndarray,
    stats: np.ndarray,
    key: str | None = None,
    *,
    color: str | None = None,
    label: str | None = None,
    markers: bool = False,
) -> None:
    style = STYLES[key] if key else {"color": color, "marker": "o", "ls": "-"}
    shade = str(color or style["color"])
    ax.fill_between(xs, stats[:, 1], stats[:, 2], color=shade, alpha=0.15, linewidth=0, zorder=2)
    ax.plot(
        xs,
        stats[:, 0],
        color=shade,
        linestyle=style["ls"],
        linewidth=LINE_WIDTH,
        marker=str(style["marker"]) if markers else None,
        markersize=4.5,
        markeredgecolor=SURFACE,
        markeredgewidth=0.8,
        label=label,
        zorder=3,
        solid_capstyle="round",
    )


def draw_points(
    ax: Axes,
    xs: Sequence[float] | np.ndarray,
    stats: np.ndarray,
    key: str,
    label: str | None = None,
) -> None:
    """Markers joined by a line, with interval bars (few x values)."""
    style = STYLES[key]
    ax.errorbar(
        xs,
        stats[:, 0],
        yerr=[stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]],
        color=str(style["color"]),
        linestyle=style["ls"],
        linewidth=LINE_WIDTH,
        marker=str(style["marker"]),
        markersize=5,
        markeredgecolor=SURFACE,
        markeredgewidth=0.8,
        elinewidth=0.9,
        capsize=0,
        label=label,
        zorder=3,
    )


def end_label(ax: Axes, x: float, y: float, text: str, dy: float = 0.0) -> None:
    ax.annotate(
        text,
        (x, y),
        xytext=(3, dy),
        textcoords="offset points",
        fontsize=6.5,
        color=INK,
        va="center",
        annotation_clip=False,
    )


def learner_legend(
    figure: Figure,
    labels: Mapping[str, str],
    keys: Sequence[str] = ORDER,
    y: float = 0.0,
    loc: Literal["lower center", "upper center"] = "lower center",
) -> None:
    handles = [
        Line2D(
            [],
            [],
            color=str(STYLES[k]["color"]),
            linestyle=STYLES[k]["ls"],
            linewidth=LINE_WIDTH,
            marker=str(STYLES[k]["marker"]),
            markersize=4.5,
            label=labels[k],
        )
        for k in keys
    ]
    figure.legend(
        handles=handles,
        loc=loc,
        bbox_to_anchor=(0.5, y),
        ncol=len(handles),
        fontsize=7,
        frameon=False,
        handlelength=2.4,
    )


def save(figure: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format=path.suffix.lstrip("."), facecolor=SURFACE)
    plt.close(figure)
    return path


def panel_label(ax: Axes, letter: str) -> None:
    ax.text(
        -0.02,
        1.14,
        letter,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        color=INK,
        va="bottom",
        ha="right",
    )


# --- Fig. 4 (fig2_social_inference): social inference -----------------------------------------------------------------


def draw_preference_prediction(ax: Axes, episodes: Sequence[Record]) -> None:
    """E1: explaining minus prior and minus logit predictor, log score by episode (expert present)."""
    reference_line(ax, 0.0)
    for other, key, text in (
        ("prior", "baseline", "vs prior predictor"),
        ("copier", "copier", "vs conditional logit"),
    ):
        xs, stats = gap_curve(episodes, "dynamics_equal", other, "log_score", "present")
        draw_curve(ax, xs, stats, key, label=text)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right", handlelength=1.8)
    style_axis(ax, "Prediction of the expert", "episode", "log score gain (nats)")


def draw_regime_mass(ax: Axes, episodes: Sequence[Record]) -> None:
    """E1: preferred-option attribution by episode (expert present)."""
    xs, stats = level_curve(episodes, "dynamics_equal", "mass_on_true_regime", "present")
    draw_curve(ax, xs, stats, "inferred")
    ax.set_ylim(0, 1)
    style_axis(ax, "Preferred-option attribution", "episode", "posterior mass")


def draw_false_belief(ax: Axes, windows: Mapping[str, Sequence[Interval]]) -> None:
    """E2: inferred minus true-belief learner, log score per step, by episode window."""
    reference_line(ax, 0.0)
    xs = np.arange(len(next(iter(windows.values()))))
    for name, key, shift in (("false belief", "inferred", -0.06), ("true belief", None, 0.06)):
        stats = np.array(windows[name])
        if key:
            draw_points(ax, xs + shift, stats, key)
        else:
            ax.errorbar(
                xs + shift,
                stats[:, 0],
                yerr=[stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]],
                color=NEUTRAL,
                linewidth=LINE_WIDTH,
                marker="o",
                markersize=5,
                markeredgecolor=SURFACE,
                markeredgewidth=0.8,
                elinewidth=0.9,
                capsize=0,
                zorder=3,
            )
        end_label(ax, xs[-1] + shift + 0.05, stats[-1, 0], name, dy=0 if key else 8)
    ax.set_xticks(xs, [f"{lo}-{hi - 1}" for lo, hi in WINDOWS])
    ax.set_xlim(-0.3, len(xs) - 0.2)
    style_axis(
        ax, "Prediction under false beliefs", "episodes", "gain over informed expert (nats/step)"
    )


def draw_kappa_bias(ax: Axes, bias: Mapping[str, Interval]) -> None:
    """E3: posterior mean κ minus true κ after the last episode, by the learner's dynamics."""
    reference_line(ax, 0.0)
    for x, (agent, key) in enumerate(
        (("dynamics_equal", "inferred"), ("dynamics_given", "true_belief"))
    ):
        draw_points(ax, [x], np.array([bias[agent]]), key)
    ax.set_xticks(
        [0, 1], [PREFERENCE_LABELS[k].replace(" ", "\n") for k in ("inferred", "true_belief")]
    )
    ax.set_xlim(-0.6, 1.6)
    style_axis(ax, "Travel-cost attribution", "", "κ bias (posterior − true)")


def draw_map_recovery(ax: Axes, bands: Mapping[str, Mapping[str, Interval]]) -> None:
    """E18: probability on the true map at the fixed step, by the expert's belief and filter."""
    keys = {
        "preference_inferred": "inferred",
        "true_belief": "true_belief",
        "aif_baseline": "baseline",
    }
    for i, (model, key) in enumerate(keys.items()):
        stats = np.array([bands[model][subset] for subset in MAP_SUBSETS])
        shift = (i - 1) * 0.18
        ax.errorbar(
            np.arange(len(MAP_SUBSETS)) + shift,
            stats[:, 0],
            yerr=[stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]],
            color=str(STYLES[key]["color"]),
            linestyle="none",
            marker=str(STYLES[key]["marker"]),
            markersize=5,
            markeredgecolor=SURFACE,
            markeredgewidth=0.8,
            elinewidth=0.9,
            capsize=0,
            zorder=3,
        )
    ax.set_xticks(range(len(MAP_SUBSETS)), list(MAP_SUBSETS.values()))
    ax.set_xlim(-0.5, len(MAP_SUBSETS) - 0.5)
    ax.set_ylim(0, 1)
    style_axis(ax, f"Map recovery at step {paper.E18_STEP}", "expert's belief", "P(true map)")


def map_recovery_bands(scored: Sequence[Record]) -> dict[str, dict[str, Interval]]:
    """{filter: {subset: interval}} of P(true map) at the fixed step, as in ``e18.p_true_map.*``."""
    at_step = [row for row in scored if row["step"] == paper.E18_STEP]
    return {
        model: {
            subset: level_band(at_step, model, "p_true_map", paper.keep(subset))
            for subset in MAP_SUBSETS
        }
        for model in paper.E18_FILTERS
    }


def figure_social_inference(results: paper.Results, out: Path) -> Path:
    preference = results.episodes("preference_learning/main")
    # The per-step common-record scores are not saved, so they are replayed once (about 100 s).
    scored = [{**row, "agent": row["model"]} for row in results.replayed("world_learning/main")]
    bias = {
        agent: as_tuple(
            seed_interval(
                paper.kappa_bias(results.episodes("preference_learning/mismatched_dynamics"), agent)
            )
        )
        for agent in ("dynamics_equal", "dynamics_given")
    }
    figure, axes = plt.subplots(2, 3, figsize=(FIGURE_WIDTH, 4.5))
    draw_kappa_bias(axes[0, 0], bias)
    draw_preference_prediction(axes[0, 1], preference)
    draw_regime_mass(axes[0, 2], preference)
    draw_false_belief(axes[1, 0], window_gaps(scored))
    draw_map_recovery(axes[1, 1], map_recovery_bands(scored))
    for ax, letter in zip(axes.flat, "abcde"):
        panel_label(ax, letter)
    axes[1, 2].axis("off")
    handles = [
        Line2D(
            [],
            [],
            color=str(STYLES[k]["color"]),
            linestyle="none",
            marker=str(STYLES[k]["marker"]),
            markersize=5,
            label=label,
        )
        for k, label in COMMON_RECORD_LABELS.items()
    ]
    axes[1, 2].legend(
        handles=handles,
        title="Updates on common records",
        loc="center left",
        fontsize=7,
        title_fontsize=7,
        frameon=False,
    )
    figure.tight_layout(w_pad=1.2, h_pad=2.0)
    return save(figure, out / "fig2_social_inference.pdf")


# --- Fig. 6 (fig3_seeking): seeking --------------------------------------------------------------------------


def draw_series(
    ax: Axes,
    xs: Sequence[float] | np.ndarray,
    stats: np.ndarray,
    index: int,
    label: str,
    dy: float = 0.0,
    style: Mapping[str, str] | None = None,
) -> None:
    """A series that is not a learner: markers joined by a line, interval bars, end label.

    ``style`` (colour and marker) overrides the neutral style ``SERIES[index]``.
    """
    style = style or SERIES[index]
    ax.errorbar(
        xs,
        stats[:, 0],
        yerr=[stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]],
        color=style["color"],
        linewidth=LINE_WIDTH,
        marker=style["marker"],
        markersize=5,
        markeredgecolor=SURFACE,
        markeredgewidth=0.8,
        elinewidth=0.9,
        capsize=0,
        zorder=3,
    )
    end_label(ax, xs[-1] + 0.1, stats[-1, 0], label, dy=dy)


def draw_expert_value(ax: Axes, value: Mapping[float, Interval]) -> None:
    """E5: preference_inferred minus aif_baseline utility against the learner's cue accuracy."""
    reference_line(ax, 0.0)
    xs = sorted(value)
    draw_points(ax, xs, np.array([value[x] for x in xs]), "inferred")
    ax.set_xticks(xs, ["1/3\n(chance)" if x == CHANCE else f"{x:g}" for x in xs])
    style_axis(ax, "Value of the expert", "learner's own cue accuracy", "utility gain")


def draw_first_waits(ax: Axes, waits: Mapping[str, Mapping[float, Interval]]) -> None:
    """E5: share of expert-present episodes whose first action is a wait."""
    for key in ("inferred", "baseline"):
        xs = sorted(waits[key])
        draw_points(ax, xs, np.array([waits[key][x] for x in xs]), key)
    ax.set_xticks(sorted(waits["inferred"]), ["1/3\n(chance)", "0.6", "0.8", "0.95"])
    ax.set_ylim(0, 1.05)
    style_axis(ax, "Waiting at step 1", "learner's own cue accuracy", "wait at step 1")


def draw_beta_cost(ax: Axes, curves: Mapping[float, tuple[np.ndarray, np.ndarray]]) -> None:
    """E10: cumulative utility, beta = 1 minus beta = 0, by episode, per expert cue accuracy."""
    reference_line(ax, 0.0)
    for accuracy in sorted(curves):
        xs, stats = curves[accuracy]
        draw_curve(ax, xs, stats, color=ACCURACY_SHADES[accuracy])
        end_label(ax, xs[-1], stats[-1, 0], f"{accuracy:g}", dy={0.95: 5, 0.8: -5}.get(accuracy, 0))
    ax.set_xlim(None, 44)
    style_axis(ax, "Cost of β, by expert accuracy", "episode", "cumulative utility, β=1 − β=0")


def draw_weights(ax: Axes, curves: Mapping[str, Sequence[Interval]]) -> None:
    """E9: joint learner's utility minus α = β = 0, against one information weight."""
    reference_line(ax, 0.0)
    for index, (label, dy) in enumerate((("α (β = 0)", 7), ("β (α = 0)", -7))):
        draw_series(ax, WEIGHTS, np.array(curves[label]), index, label, dy)
    ax.set_xticks(WEIGHTS)
    ax.set_xlim(-0.2, WEIGHTS[-1] + 0.9)
    style_axis(ax, "Information weights, 9 steps", "weight", "utility − (α = β = 0)")


def weight_curves(rows: Sequence[Record]) -> dict[str, list[Interval]]:
    """Utility minus α = β = 0 (expert-present episodes) as α rises at β = 0, and β at α = 0."""
    present = paper.keep("present")

    def gap(a: int, b: int) -> Interval:
        if a == b == 0:
            return (0.0, 0.0, 0.0)
        return gap_band(
            rows, f"preference_inferred_a{a}_b{b}", paper.LEARNER_A0_B0, "utility", present
        )

    return {
        "α (β = 0)": [gap(w, 0) for w in WEIGHTS],
        "β (α = 0)": [gap(0, w) for w in WEIGHTS],
    }


def cue_value(
    chance_rows: Sequence[Record], cue_rows: Sequence[Record]
) -> tuple[dict[float, Interval], dict[str, dict[float, Interval]]]:
    """The expert's value and step-1 waits by cue accuracy, on expert-present episodes."""
    value: dict[float, Interval] = {}
    waits: dict[str, dict[float, Interval]] = {"inferred": {}, "baseline": {}}
    cases = [(CHANCE, chance_rows, "preference_inferred_a0_b0", "aif_baseline_a0")]
    cases += [
        (q, cue_rows, f"preference_inferred_q{q:g}", f"aif_baseline_q{q:g}") for q in CUE_ACCURACIES
    ]
    for q, rows, inferred, baseline in cases:
        present = paper.keep("present")
        value[q] = gap_band(rows, inferred, baseline, "utility", present)
        waits["inferred"][q] = level_band(rows, inferred, "waited_first", present)
        waits["baseline"][q] = level_band(rows, baseline, "waited_first", present)
    return value, waits


def accuracy_is(level: float) -> Keep:
    return lambda row: float(row["truth_expert_cue_accuracy"]) == level


def beta_cost_curves(rows: Sequence[Record]) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Cumulative utility difference by episode, within the inferred-reliability learner."""
    levels = sorted({float(r["truth_expert_cue_accuracy"]) for r in rows})
    return {
        level: gap_curve(
            rows,
            "reliability_inferred_b1",
            "reliability_inferred_b0",
            "cumulative_utility",
            "all",
            also=accuracy_is(level),
        )
        for level in levels
    }


def figure_seeking(results: paper.Results, out: Path) -> Path:
    value, waits = cue_value(
        results.episodes("world_learning/main_bonus_off"),
        results.episodes("world_learning/learner_cues"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(FIGURE_WIDTH, 4.7))
    draw_expert_value(axes[0, 0], value)
    draw_first_waits(axes[0, 1], waits)
    draw_weights(axes[1, 0], weight_curves(results.episodes("world_learning/alpha_beta")))
    draw_beta_cost(
        axes[1, 1], beta_cost_curves(results.episodes("world_learning/expert_reliability"))
    )
    learner_legend(figure, WORLD_LABELS, ("inferred", "baseline"), y=1.0, loc="upper center")
    for ax, letter in zip(axes.flat, "abcd"):
        panel_label(ax, letter)
    figure.tight_layout(w_pad=1.6, h_pad=1.8, rect=(0, 0, 1, 0.94))
    return save(figure, out / "fig3_seeking.pdf")


# --- Fig. 5 (fig4_acquisition_use): task utility ---------------------------------------------------------------------

BUDGETS = (("main_bonus_off", "9 steps"), ("longer_episodes_bonus_off", "12 steps"))
LEARNER = "preference_inferred_a0_b0"


def draw_joint_gaps(
    ax: Axes,
    gaps: Mapping[str, Sequence[Interval]],
    title: str,
    ylabel: str,
    dys: Sequence[float] = (7, -7),
    styles: Mapping[str, Mapping[str, str]] | None = None,
) -> None:
    """Joint minus a control, utility per expert-present episode, by episode budget.

    One series per entry of ``gaps``, offset side by side; ``styles`` maps a label to its colour
    and marker (default: the neutral ``SERIES``).
    """
    reference_line(ax, 0.0)
    xs = np.arange(len(BUDGETS))
    shifts = 0.16 * (np.arange(len(gaps)) - (len(gaps) - 1) / 2)
    for index, (label, shift) in enumerate(zip(gaps, shifts)):
        style = styles[label] if styles else None
        draw_series(ax, xs + shift, np.array(gaps[label]), index, label, dys[index], style)
    ax.set_xticks(xs, [text for _, text in BUDGETS])
    ax.set_xlim(-0.4, len(BUDGETS) - 0.1)
    ax.margins(y=0.15)
    style_axis(ax, title, "episode budget", ylabel)


def joint_gaps(
    results: paper.Results, control: str, subsets: Mapping[str, str]
) -> dict[str, list[Interval]]:
    """{series label: [interval per budget]} of the joint learner minus ``control``."""
    rows = [results.episodes(paper.wl(folder)) for folder, _ in BUDGETS]
    return {
        label: [
            gap_band(r, LEARNER, control, "utility", paper.keep(f"present+{subset}")) for r in rows
        ]
        for label, subset in subsets.items()
    }


def draw_utility_by_goal(ax: Axes, rows: Sequence[Record], goal: str, show_ylabel: bool) -> None:
    """E6: utility by episode for one expert goal (expert-present episodes), α = β = 0 learners."""
    for key, agent in (
        ("baseline", "aif_baseline_a0"),
        ("true_belief", "true_belief_a0_b0"),
        ("inferred", LEARNER),
    ):
        xs, stats = level_curve(rows, agent, "utility", f"present+{goal}", 4)
        draw_curve(ax, xs, stats, key)
    style_axis(
        ax, f"{goal.capitalize()} expert, 9 steps", "episode", "utility" if show_ylabel else ""
    )


def figure_acquisition_use(results: paper.Results, out: Path) -> Path:
    figure, axes = plt.subplots(2, 2, figsize=(FIGURE_WIDTH, 4.7))
    draw_joint_gaps(
        axes[0, 0],
        joint_gaps(
            results,
            "aif_baseline_a0",
            {"all experts": "all", "red expert": "red", "blue expert": "blue"},
        ),
        "Joint inference − independent",
        "utility gain per episode",
        dys=(0, 8, -8),
        styles=GOAL_STYLES,
    )
    draw_joint_gaps(
        axes[0, 1],
        joint_gaps(
            results,
            "true_belief_a0_b0",
            {"false belief": "false_belief", "true belief": "true_belief"},
        ),
        "Joint inference − informed expert",
        "",
        dys=(7, -9),
    )
    main = results.episodes("world_learning/main_bonus_off")
    draw_utility_by_goal(axes[1, 0], main, "red", show_ylabel=True)
    draw_utility_by_goal(axes[1, 1], main, "blue", show_ylabel=False)
    learner_legend(figure, WORLD_LABELS, y=1.0, loc="upper center")
    for ax, letter in zip(axes.flat, "abcd"):
        panel_label(ax, letter)
    figure.tight_layout(w_pad=1.6, h_pad=1.8, rect=(0, 0, 1, 0.94))
    return save(figure, out / "fig4_acquisition_use.pdf")


def draw_paper_figures(results: paper.Results, out: Path) -> list[Path]:
    """Write Figs. 4 to 6 (``fig2_*``, ``fig3_*``, ``fig4_*``) as PDF into ``out``."""
    return [
        figure_social_inference(results, out),
        figure_seeking(results, out),
        figure_acquisition_use(results, out),
    ]
