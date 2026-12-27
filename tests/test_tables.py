"""The tables of each part on small tables worked by hand, and the files written from them."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from social_learning.analysis import paper, tables
from social_learning.env import BLUE, EMPTY, NO_PATCH, RED, STAY

SQUARE = ("full", "true_belief", "egocentric", "egocentric_true_belief")
OTHERS = ("mind_only", "no_look_ahead", "reaction", "solitary")
ASSUMED = ("assumes_70", "assumes_100")


def evaluator(seeds: int = 4) -> pd.DataFrame:
    """Seeds 0, 1 want the learner's food, 2, 3 the other; odd seeds are cued the wrong map."""
    return pd.DataFrame(
        {
            "seed": seed,
            "episode": 1,
            "contents": 0,
            "expert_cue": seed % 2,
            "expert_wants": RED if seed < 2 else BLUE,
            "expert_survived": int(seed > 0),
            "expert_first_patch": None if seed == 3 else 0,
        }
        for seed in range(seeds)
    )


def config(part: str, accuracies: dict[str, float], right: str, **expert: Any) -> dict[str, Any]:
    """The settings the analysis reads; every learner infers and differs in accuracy only."""
    entries = [
        {"name": name, "kind": "explains", "preference": "inferred", "accuracy": value}
        for name, value in accuracies.items()
    ]
    return {
        "episode": "foraging",
        "analysis": {"part": part, "right": right},
        "run": {"root_seed": 1, "steps_per_episode": 9},
        "expert": {"accuracy": 0.7, "horizon": 9, **expert},
        "learner": {"accuracy": 1 / 6, "horizon": 9},
        "agents": entries,
    }


MAIN = config("2", {"full": 0.7, "true_belief": 1.0, "mind_only": 0.7}, "full")
MAIN["agents"][-1]["actual_accuracy"] = 1 / 6


def make_run(
    survived: dict[str, float],
    name: str = "foraging",
    settings: dict[str, Any] = MAIN,
    **extra: Any,
) -> tables.Run:
    episodes = pd.DataFrame(
        {
            "agent": agent,
            "seed": seed,
            "episode": 1,
            "survived": value,
            "steps": 2 + seed,
            "true_map_end": 0.5,
        }
        for agent, value in survived.items()
        for seed in range(4)
    )
    truth = evaluator()
    joined = tables.with_truth(episodes, truth)
    return tables.Run(name, joined, tables.truth_columns(truth), settings, **extra)


def value(rows: list[tables.Row], quantity: str, group: str) -> float:
    found = [row for row in rows if (row["quantity"], row["group"]) == (quantity, group)]
    assert len(found) == 1, (quantity, group, len(found))
    return float(found[0]["estimate"])


def test_truth_says_who_the_expert_was() -> None:
    truth = tables.truth_columns(evaluator())
    assert list(truth["expert_type"]) == ["same_food"] * 2 + ["other_food"] * 2
    assert list(truth["expert_cue_right"]) == ["right", "wrong", "right", "wrong"]


def foraging_run(**extra: Any) -> tables.Run:
    survived = dict(zip(SQUARE, (1.0, 0.5, 0.25, 0.0)))
    return make_run({**survived, **dict.fromkeys(OTHERS, 0.25)}, **extra)


def test_part_2_levels_gains_and_interaction() -> None:
    """Percent; interaction 100 - 50 - 25 + 0 = 25 points."""
    rows = tables.part_2(foraging_run())
    cell = "agent=full,expert=other_food,expert_cue=wrong"
    assert value(rows, "survived", cell) == 100
    gain = "agent=full-solitary,expert=all,expert_cue=all"
    assert value(rows, "survived", gain) == 75
    assert value(rows, "survived", "agent=interaction,expert=all") == pytest.approx(25)
    assert value(rows, "true_map_end", "agent=full,expert=all,expert_cue=all") == 50
    assert not [row for row in rows if "records=" in row["group"]]


def test_part_2_the_expert_and_eating_by_step() -> None:
    """Expert survived: seeds 1 to 3. Its first patch holds red in maps 0 and 1: seeds 0 and 1
    want red, seed 2 wants blue and seed 3 reached none. Eating takes 2, 3, 4, 5 steps."""
    run = foraging_run()
    rows = tables.part_2(run)
    assert value(rows, "expert_survived", "agent=expert,expert=all,expert_cue=all") == 75
    assert value(rows, "expert_survived", "agent=expert,expert=same_food,episode=1") == 50
    assert value(tables.first_cued(run), "expert_first_cued", "agent=expert") == 50
    assert value(rows, "eaten_by_step", "agent=full,step=1") == 0
    assert value(rows, "eaten_by_step", "agent=full,step=3") == 50
    assert value(rows, "eaten_by_step", "agent=full,step=9") == 100


def test_success_is_split_by_the_first_patch_seen() -> None:
    """Red first; blue then red; empty and never red; no patch seen at all."""
    label = {"agent": "full", "episode": 1}
    episodes = pd.DataFrame({**label, "seed": range(4), "survived": [1, 1, 0, 0]})
    seen = {0: (NO_PATCH, RED), 1: (BLUE, RED), 2: (EMPTY, NO_PATCH), 3: (NO_PATCH, NO_PATCH)}
    steps = pd.DataFrame(
        {**label, "seed": seed, "step": step, "patch": patch}
        for seed, patches in seen.items()
        for step, patch in reversed(list(enumerate(patches, start=1)))
    )
    split = tables.with_checks(episodes, steps)
    assert list(split["survived_first_check"]) == [1, 0, 0, 0]
    assert list(split["survived_later"]) == [0, 1, 0, 0]
    assert list(split["first_missed"]) == [0, 1, 1, 0]


def test_same_records_are_grouped_by_the_truth() -> None:
    label = {"seed": range(4), "episode": 1, "fingerprint": "f", "checked": 1}
    knows = pd.DataFrame({"agent": "true_belief", **label})
    full = pd.DataFrame({"agent": "full", **label, "true_map_before": 0.7})
    saved = pd.concat([knows.assign(true_map_before=[0.1, 0.4, 0.3, 0.6]), full])
    rows = tables.same_records_rows(foraging_run(derived={"same_records": saved}))
    group = "records=full,agent=true_belief,expert=all,expert_cue=wrong"
    assert value(rows, "true_map_before", group) == pytest.approx(50)
    difference = "records=full,agent=full-true_belief,expert=all,expert_cue=wrong"
    assert value(rows, "true_map_before", difference) == pytest.approx(20)
    assert {row["quantity"] for row in rows} == {"true_map_before"}


def test_assumption_cells_come_from_the_entries() -> None:
    """Only learners that differ from the right one in that assumption alone are cells."""
    settings = config("2", {"full": 0.7, "true_belief": 1.0}, "full")
    settings["agents"] += [
        {**settings["agents"][0], "name": "no_look_ahead", "foresee_expert": False},
        {**settings["agents"][0], "name": "short", "expert_horizon": 3},
        {**settings["agents"][0], "name": "mind_only", "actual_accuracy": 1 / 6},
        {"name": "solitary", "kind": "alone"},
    ]
    assert tables.assumption_cells(settings) == {
        "accuracy": {70: "full", 100: "true_belief"},
        "expert_horizon": {3: "short", 9: "full"},
    }


def test_wrong_assumptions_without_foraging_leave_out_only_the_contrasts_with_alone() -> None:
    settings = config("2", dict(zip(ASSUMED, (0.7, 1.0))), "assumes_100", accuracy=1.0)
    run = make_run(dict(zip(ASSUMED, (0.25, 1.0))), "expert_accuracy_100", settings=settings)
    rows = paper.all_tables({"expert_accuracy_100": run})
    assert value(rows, "survived", "agent=assumes_100-assumes_70,true=100,assumed=70") == 75
    assert not [row for row in rows if "solitary" in row["group"]]


def test_wrong_assumptions_cells_cost_and_noticeable() -> None:
    """Expert right 70%: full 1.0, true belief 0.5, solitary 0.25."""
    saved = pd.DataFrame(
        {"agent": "true_belief", "seed": range(4), "episode": 1, "log_score": -3.0}
    ).assign(right_log_score=-1.0)
    run = foraging_run(derived={"noticeable": saved})
    rows = tables.wrong_assumptions({"foraging": run})
    assert value(rows, "survived", "agent=true_belief-solitary,true=70,assumed=100") == 25
    assert value(rows, "survived", "agent=full-true_belief,true=70,assumed=100") == 50
    assert value(rows, "noticeable", "agent=true_belief") == 2


def choosing_run(**extra: Any) -> tables.Run:
    """Survival: curious 1.0 after 2 glimpses and 0.5 otherwise, random pick 0.25, never watched
    0.0, told its wants 0.75, solitary 0.0."""
    levels = {"never_watched": 0.0, "told_wants": 0.75, "solitary": 0.0}
    rows = [(agent, 0, value) for agent, value in levels.items()]
    rows += [("curious", n, 1.0 if n == 2 else 0.5) for n in (1, 2, 3)]
    rows += [("random_pick", n, 0.25) for n in (1, 2, 3)]
    episodes = pd.DataFrame(
        {
            "agent": agent,
            "seed": seed,
            "glimpses": glimpses,
            "survived": survived,
            "steps": 9,
            "want_right": None if agent == "solitary" else 1.0,
        }
        for agent, glimpses, survived in rows
        for seed in range(4)
    )
    truth = evaluator().drop(columns="episode")
    settings = config("3", {}, "curious")
    joined = tables.with_truth(episodes, truth)
    return tables.Run("choosing", joined, tables.truth_columns(truth), settings, **extra)


def test_part_3_contrasts_pair_seeds_across_numbers_of_glimpses() -> None:
    rows = tables.part_3(choosing_run())

    def survived(agent: str, glimpses: object) -> float:
        return value(rows, "survived", f"agent={agent},expert=all,glimpses={glimpses}")

    assert survived("curious", 2) == 100 and survived("never_watched", 0) == 0
    assert survived("curious-random_pick", 1) == 25
    assert survived("curious-random_pick", "all") == pytest.approx(125 / 3)
    assert survived("curious-never_watched", 3) == 50
    assert survived("told_wants-never_watched", 0) == 75
    assert survived("curious-random_pick", "2-3") == 75
    assert not [
        row for row in rows if "solitary" in row["group"] and row["quantity"] == "want_right"
    ]


def test_part_3_picked_against_offered() -> None:
    """Two offers, the first picked: distance 6 against 4 for curious, 4 against 6 for random."""
    saved = pd.DataFrame(
        {
            "agent": agent,
            "seed": seed,
            "glimpse": 1,
            "offer": offer,
            "picked": int(offer == 0),
            "food_distance": distance,
            "different_directions": int(offer == 0),
            "wants_information": 0.5,
            "cue_information": 0.25,
        }
        for agent, distances in (("curious", (6, 2)), ("random_pick", (4, 8)))
        for offer, distance in enumerate(distances)
        for seed in range(4)
    )
    rows = tables.part_3(choosing_run(derived={"situations": saved}))
    assert value(rows, "food_distance", "agent=curious,offers=offered,glimpse=1") == 4
    assert value(rows, "food_distance", "agent=curious,offers=picked-offered,glimpse=all") == 2
    assert value(rows, "food_distance", "agent=curious-random_pick,offers=picked,glimpse=1") == 2
    assert value(rows, "different_directions", "agent=curious,offers=picked,glimpse=1") == 100


def test_a_learner_with_its_own_map_counts_waiting_at_step_1() -> None:
    """Full stays in 2 of 4 runs, solitary never: 50 points."""
    steps = pd.DataFrame(
        {"agent": agent, "seed": seed, "episode": 1, "step": step, "action": action}
        for agent in ("full", "solitary")
        for seed in range(4)
        for step, action in ((1, STAY if agent == "full" and seed < 2 else 0), (2, STAY))
    )
    settings = config("supplementary", {}, "full")
    settings["learner"]["accuracy"] = 0.7
    run = make_run({"full": 1.0, "solitary": 0.0}, "learner_accuracy_70", settings, steps=steps)
    rows = paper.beside_solitary(run, None)
    assert value(rows, "stayed", "agent=full-solitary,prior=70,expert=all") == 50


def test_a_robustness_config_compares_with_its_own_alone_and_the_right_learner() -> None:
    settings = config("supplementary", {}, "full")
    run = make_run({"full": 1.0, "true_belief": 0.5, "solitary": 0.25}, "food_2", settings)
    rows = paper.beside_solitary(run, None)
    assert value(rows, "survived", "agent=true_belief-solitary,expert=all") == 25
    assert value(rows, "survived", "agent=full-true_belief,expert=all") == 50
    by_cue = {row["group"] for row in rows if "expert_cue=" in row["group"]}
    assert "agent=full-solitary,expert=all,expert_cue=wrong" in by_cue


def test_a_config_without_any_alone_leaves_out_the_gains() -> None:
    settings = config("supplementary", {}, "full")
    run = make_run({"full": 1.0, "true_belief": 0.5}, "expert_horizon_3", settings)
    rows = paper.beside_solitary(run, None)
    assert value(rows, "survived", "agent=full-true_belief,expert=all") == 50
    assert not [row for row in rows if "solitary" in row["group"]]


def cueless_run(part: str = "4") -> tables.Run:
    """An expert that smells food: no cue in the evaluator."""
    survived = {"full": 1.0, "true_belief": 0.5, "solitary": 0.25}
    settings = config(part, {"full": 0.7, "true_belief": 1.0}, "full", kind="smells_food")
    truth = evaluator().assign(expert_cue=np.nan)
    episodes = make_run(survived).episodes.drop(columns=["expert_type", "expert_cue_right"])
    joined = tables.with_truth(episodes, truth)
    return tables.Run("expert_smells_food", joined, tables.truth_columns(truth), settings)


def test_part_4_food_found_and_the_expert_without_a_cue() -> None:
    """Expert survived: seeds 1 to 3. No rows by cue, and no assumption about the expert's
    forager is right or wrong."""
    run = cueless_run()
    assert set(run.truth["expert_cue_right"]) == {"none"}
    rows = paper.all_tables({run.name: run})
    assert {row["part"] for row in rows} == {"4"}
    assert value(rows, "survived", "agent=full-solitary,expert=all") == 75
    assert value(rows, "survived", "agent=full-true_belief,expert=all") == 50
    assert value(rows, "expert_survived", "agent=expert,expert=all,expert_cue=all") == 75
    groups = {row["group"] for row in rows}
    assert not [
        group for group in groups if "expert_cue=right" in group or "expert_cue=wrong" in group
    ]
    assert not [row for row in rows if "assumed=" in row["group"]]
    assert not tables.first_cued(run)


def test_surprise_against_the_learner_that_knows_the_rule() -> None:
    """Explains is 1 nat more surprised than the one that knows the rule."""
    label = {"seed": range(4), "episode": 1, "wants": "told", "fingerprint": "f"}
    columns = dict.fromkeys(tables.SURPRISE, 0.5)
    saved = pd.concat(
        [
            pd.DataFrame({"agent": "knows_rule", **label, **columns}),
            pd.DataFrame({"agent": "full", **label, **columns, "moves_log_score_3": -0.5}),
        ]
    )
    rows = tables.surprise_rows(replace(cueless_run(), derived={"surprise": saved}))
    group = "agent=full-knows_rule,expert=all,wants=told"
    assert value(rows, "moves_log_score_3", group) == -1
    assert value(rows, "map_bits_end", "agent=knows_rule,expert=other_food,wants=told") == 0.5


def test_explanations_by_episode_against_full_inference() -> None:
    weighs = pd.DataFrame(
        {"seed": range(4), "episode": 1, "belief_same_as_me": 0.25, "map_bits_3": 1.5}
    )
    full = pd.DataFrame(
        {"seed": range(4), "episode": 1, "agent": "full", "wants": "told", "map_bits_3": 0.5}
    )
    run = replace(cueless_run(), derived={"explanations": weighs, "surprise": full})
    rows = tables.explanation_rows(run)
    group = "agent=weighs_explanations,episode=1"
    assert value(rows, "belief_same_as_me", group) == 25
    assert value(rows, "map_bits_3", group) == 1.5
    assert value(rows, "map_bits_3", "agent=weighs_explanations-full,episode=1") == 1


def test_part_4_with_a_forager_keeps_the_wrong_assumptions() -> None:
    settings = config("4", {"told_look_ahead": 0.7}, "told_look_ahead", horizon=3)
    settings["agents"][0]["expert_horizon"] = 3
    settings["agents"].append({**settings["agents"][0], "name": "full"})
    del settings["agents"][-1]["expert_horizon"]
    run = make_run({"told_look_ahead": 1.0, "full": 0.25}, "expert_horizon_3", settings)
    rows = tables.wrong_assumptions({run.name: run})
    group = "agent=told_look_ahead-full,expert_horizon=3,assumed=9"
    assert value(rows, "survived", group) == 75
    assert {row["part"] for row in rows} == {"4"}


def test_paper_files_and_the_reference_check(tmp_path: Path) -> None:
    rows = tables.part_2(foraging_run())
    group = "agent=full-solitary,expert=all,expert_cue=all"
    text = paper.tex(rows)
    assert f"\\@namedef{{pn@2/survived/{group}/foraging}}{{$75.0$}}" in text
    reference = tmp_path / "printed.csv"
    printed = {"part": "2", "quantity": "survived", "group": group, "config": "foraging"}
    wanted = [
        {**printed, "estimate": "75.0", "lower": "", "upper": ""},
        {**printed, "estimate": "74.0", "lower": "", "upper": ""},
    ]
    paper.write_csv(reference, wanted, list(wanted[0]))
    problems = paper.check(rows, reference)
    assert len(problems) == 1 and "vs printed 74.0" in problems[0]
