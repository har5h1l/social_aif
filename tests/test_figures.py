import csv
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from social_learning.analysis.figures import (
    FIGURES,
    LEARNERS,
    Numbers,
    gain,
    other_experts,
    other_experts_all,
    write_figures,
)
from social_learning.analysis.tables import COLUMNS

EXPERTS = ("all", "same_food", "other_food")


def rows() -> list[tuple[str, str, str]]:
    """``config, quantity, group`` of every row the figures read, and no other."""
    three = ("full", "true_belief", "egocentric")
    five = (*three, "mind_only", "solitary")
    compared = (
        *three,
        "mind_only",
        "egocentric_true_belief",
        "reaction",
        "no_look_ahead",
        "no_social_curiosity",
    )
    out = []
    for quantity, agent, state in product(
        ("want_right", "moves_right"),
        ("full", "true_belief", "frequency"),
        ("right", "wrong"),
    ):
        out.append(("watching", quantity, f"agent={agent},expert_cue={state}"))
    for expert, episode in product(EXPERTS, range(1, 7)):
        cell = f"expert={expert},episode={episode}"
        out.append(("foraging", "expert_survived", f"agent=expert,{cell}"))
        out += [("foraging", "survived", f"agent={agent},{cell}") for agent in five]
    for agent, expert in product(compared, EXPERTS):
        out.append(
            ("foraging", "survived", f"agent={agent}-solitary,expert={expert},expert_cue=all")
        )
    for state in ("all", "right", "wrong"):
        group = f"agent=full-mind_only,expert=all,expert_cue={state}"
        out.append(("foraging", "survived", group))
    for quantity in ("want_right", "survived"):
        for agent, glimpses in product(("curious", "random_pick"), (1, 2, 3)):
            group = f"agent={agent},expert=all,glimpses={glimpses}"
            out.append(("choosing", quantity, group))
        references = ["told_wants", "never_watched"] + ["solitary"] * (quantity == "survived")
        out += [("choosing", quantity, f"agent={a},expert=all,glimpses=0") for a in references]
    for agent, assumed in (("full", 70), ("true_belief", 100)):
        out.append(("foraging", "survived", f"agent={agent}-solitary,true=70,assumed={assumed}"))
    for assumed in (70, 100):
        group = f"agent=assumes_{assumed}-solitary,true=100,assumed={assumed}"
        out.append(("expert_accuracy_100", "survived", group))
    for agent, step in product(five, range(1, 10)):
        out.append(("foraging", "eaten_by_step", f"agent={agent},step={step}"))
    beside = "solitary,expert=all"
    for config in ("expert_smells_food", "expert_ignores_food", "expert_scripted"):
        agents = three if config == "expert_scripted" else (*three, "no_look_ahead")
        out += [(config, "survived", f"agent={agent}-{beside}") for agent in agents]
    for agent in ("told_look_ahead", *three, "no_look_ahead"):
        out.append(("expert_horizon_3", "survived", f"agent={agent}-{beside}"))
    read = {
        "foraging": ("full",),
        "expert_smells_food": ("full", "knows_rule"),
        "expert_ignores_food": ("full", "knows_rule"),
        "expert_horizon_3": ("full", "told_look_ahead"),
    }
    for quantity, (config, agents) in product(("moves_log_score_3", "map_bits_3"), read.items()):
        out += [(config, quantity, f"agent={a},expert=all,wants=told") for a in agents]
    right = {
        "foraging": "same_as_me",
        "expert_smells_food": "smells_food",
        "expert_ignores_food": "ignores_food",
        "expert_horizon_3": "plans_3",
    }
    for (config, name), episode in product(right.items(), (1, 2, 6)):
        group = f"agent=weighs_explanations,episode={episode}"
        out.append((config, f"belief_{name}", group))
    for config, agent in product(
        ("all_layouts", "food_2", "food_8", "steps_8", "unexplained_5pct"), (*three, "mind_only")
    ):
        out.append((config, "survived", f"agent={agent}-{beside}"))
    group = "agent=full-solitary,prior=70,expert=all"
    out.append(("learner_accuracy_70", "survived", group))
    return out


def write_table(path: Path, keys: list[tuple[str, str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for config, quantity, group in keys:
            writer.writerow(("2", quantity, group, 60.0, 55.0, 65.0, 50, config))


def test_every_figure_is_written(tmp_path: Path) -> None:
    table = tmp_path / "paper.csv"
    write_table(table, rows())
    written = write_figures(table, tmp_path / "figures")
    names = {f"{f.__name__}.{suffix}" for f in FIGURES for suffix in ("pdf", "png")}
    assert {path.name for path in written} == names
    assert all(path.stat().st_size > 0 for path in written)


@pytest.mark.parametrize(
    "missing",
    [
        ("watching", "moves_right", "agent=frequency,expert_cue=wrong"),
        ("foraging", "expert_survived", "agent=expert,expert=other_food,episode=6"),
        ("choosing", "survived", "agent=solitary,expert=all,glimpses=0"),
        ("foraging", "survived", "agent=full-mind_only,expert=all,expert_cue=wrong"),
        ("expert_ignores_food", "map_bits_3", "agent=knows_rule,expert=all,wants=told"),
        ("learner_accuracy_70", "survived", "agent=full-solitary,prior=70,expert=all"),
    ],
)
def test_a_missing_row_is_named(tmp_path: Path, missing: tuple[str, str, str]) -> None:
    table = tmp_path / "paper.csv"
    write_table(table, [key for key in rows() if key != missing])
    config, quantity, group = missing
    with pytest.raises(ValueError, match=f"config={config} quantity={quantity} group={group}"):
        write_figures(table, tmp_path / "figures")
    assert not (tmp_path / "figures").exists()


def test_learners_have_their_own_colours() -> None:
    colours = [look.color for look in LEARNERS.values()]
    assert len(set(colours)) == len(colours)


def test_the_points_drawn_are_the_rows_their_labels_name(tmp_path: Path) -> None:
    """Every row has a value of its own, so a point drawn from another row shows."""
    table = tmp_path / "paper.csv"
    keys = rows()
    write_table(table, keys)
    frame = pd.read_csv(table)
    frame["estimate"] = np.arange(len(frame)) + 100.0
    frame["lower"], frame["upper"] = frame["estimate"] - 1, frame["estimate"] + 1
    frame.to_csv(table, index=False)
    numbers = Numbers(table)

    def value(config: str, quantity: str, group: str) -> float:
        return 100.0 + keys.index((config, quantity, group))

    def drawn(ax) -> list[float]:
        """The points of a panel, row by row from the top."""
        points = [bar.lines[0].get_xydata()[0] for bar in ax.containers]
        return [x for x, _ in sorted(points, key=lambda point: point[1])]

    beside = "agent={}-solitary,expert=all"
    found = [
        value("foraging", "survived", beside.format("full") + ",expert_cue=all"),
        value("expert_smells_food", "survived", beside.format("full")),
        value("expert_ignores_food", "survived", beside.format("full")),
        value("expert_horizon_3", "survived", beside.format("full")),
        value("expert_horizon_3", "survived", beside.format("told_look_ahead")),
    ]
    panels = other_experts(numbers).axes
    assert drawn(panels[0]) == found
    order = (
        ("foraging", "full"),
        ("expert_smells_food", "full"),
        ("expert_smells_food", "knows_rule"),
        ("expert_ignores_food", "full"),
        ("expert_ignores_food", "knows_rule"),
        ("expert_horizon_3", "full"),
        ("expert_horizon_3", "told_look_ahead"),
    )
    for ax, quantity in zip(panels[1:3], ("moves_log_score_3", "map_bits_3")):
        group = "agent={},expert=all,wants=told"
        assert drawn(ax) == [value(c, quantity, group.format(agent)) for c, agent in order]

    right = (
        ("foraging", "same_as_me"),
        ("expert_smells_food", "smells_food"),
        ("expert_ignores_food", "ignores_food"),
        ("expert_horizon_3", "plans_3"),
    )
    assert drawn(panels[3]) == [
        value(config, f"belief_{name}", f"agent=weighs_explanations,episode={episode}")
        for config, name in right
        for episode in (1, 2, 6)
    ]

    order_beside_the_short_planner = (
        "full",
        "true_belief",
        "egocentric",
        "no_look_ahead",
        "told_look_ahead",
    )
    assert drawn(other_experts_all(numbers).axes[0])[-5:] == [
        value("expert_horizon_3", "survived", beside.format(agent))
        for agent in order_beside_the_short_planner
    ]

    *_, by_cue = gain(numbers).axes
    names = [label.get_text() for label in by_cue.get_yticklabels()]
    assert names == ["all episodes", "expert's cue correct", "expert's cue wrong"]
    group = "agent=full-mind_only,expert=all,expert_cue={}"
    expected = [value("foraging", "survived", group.format(m)) for m in ("all", "right", "wrong")]
    assert drawn(by_cue) == expected
