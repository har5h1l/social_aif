"""Saved episodes and glimpses replayed through learners, and the derived tables."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from social_learning.analysis import paper, replays
from social_learning.analysis.rules import knows_rule
from social_learning.configs import load_settings, stream_rng
from social_learning.env import BLUE, MAPS, RED, layouts
from social_learning.episodes import draw_world, expert_walk, replay, watched
from social_learning.learners import make_learner
from social_learning.loop import run_config
from social_learning.runs import load
from social_learning.scores import belief_scores, log_score, watch_row

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "tests"


@pytest.fixture(scope="module")
def folders(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("runs")
    return {
        name: run_config(CONFIGS / f"tiny_{name}.toml", scale="smoke", output_root=root)
        for name in ("foraging", "watching", "choosing")
    }


def _same(found: dict[str, Any], saved: dict[str, Any]) -> None:
    """Exactly equal; an empty saved cell stands for None."""
    for column, value in found.items():
        if value is None:
            assert pd.isna(saved[column]), column
        else:
            assert value == saved[column], column


@pytest.mark.parametrize("name", ["foraging", "watching"])
def test_replay_gives_back_every_saved_belief(folders: dict[str, Path], name: str) -> None:
    folder = folders[name]
    settings = load_settings(folder)
    episodes, steps = load(folder, "episodes"), load(folder, "steps")
    truths = load(folder, "evaluator").set_index(["seed", "episode"]).to_dict("index")
    for entry in settings["agents"]:
        for seed in episodes["seed"].unique():
            own = episodes[(episodes["agent"] == entry["name"]) & (episodes["seed"] == seed)]
            lived_rows = steps[(steps["agent"] == entry["name"]) & (steps["seed"] == seed)]
            learner = make_learner(entry, settings)
            replayed = replays.replay_episodes(learner, settings, own, lived_rows)
            for episode, begun, lived in replayed:
                world = replays._world(settings, episode, truths[seed, episode["episode"]])
                if name == "watching":
                    _same(watch_row(lived, begun, world), episode)
                    continue
                before, checked = replays.before_first_check(lived)
                assert int(checked) == episode["checked"]
                _same(belief_scores(before.belief, world, "before"), episode)
                _same(belief_scores(lived[-1].belief, world, "end"), episode)
                _same({"log_score": log_score(lived)}, episode)


def test_saved_steps_needs_no_evaluator_column(folders: dict[str, Path]) -> None:
    folder = folders["foraging"]
    episode = load(folder, "episodes").iloc[0].to_dict()
    steps = load(folder, "steps")
    rows = steps[
        (steps["agent"] == episode["agent"])
        & (steps["seed"] == episode["seed"])
        & (steps["episode"] == episode["episode"])
    ]
    pairs = replays.saved_steps(load_settings(folder), episode, rows.to_dict("records"))
    assert [action for action, _ in pairs] == [None, *rows["action"]]
    assert pairs[-1][1].finished == bool(episode["survived"])


def test_same_records_of_full_equals_its_own_columns(folders: dict[str, Path]) -> None:
    folder = folders["foraging"]
    replays.same_records(folder)
    derived = replays.load_derived(folder, "same_records")
    assert set(derived["agent"]) == {"full", "mind_only", "egocentric_true_belief", "reaction"}
    assert derived[derived["agent"] == "reaction"]["expert_score_before"].isna().all()
    saved = load(folder, "episodes")
    saved = saved[saved["agent"] == "full"].reset_index(drop=True)
    again = derived[derived["agent"] == "full"].reset_index(drop=True)
    shared = [c for c in again.columns if c in saved.columns and c != "agent"]
    pd.testing.assert_frame_equal(again[shared], saved[shared], check_exact=True)


def test_noticeable_of_the_right_learner_is_its_own_score(folders: dict[str, Path]) -> None:
    folder = folders["foraging"]
    replays.noticeable(folder, "full", workers=2)
    derived = replays.load_derived(folder, "noticeable")
    assert set(derived["agent"]) == {
        "full",
        "mind_only",
        "egocentric_true_belief",
        "no_look_ahead",
        "no_social_curiosity",
    }
    right = derived[derived["agent"] == "full"]
    assert (right["log_score"] == right["right_log_score"]).all()


def test_stale_derived_table_is_refused(folders: dict[str, Path]) -> None:
    path = replays.same_records(folders["foraging"])
    frame = pd.read_csv(path)
    frame.assign(fingerprint="other").to_csv(path, index=False)
    with pytest.raises(ValueError, match="out of date"):
        replays.load_derived(folders["foraging"], "same_records")


def test_the_paper_rebuilds_derived_tables_left_by_an_earlier_scale(
    folders: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Derived tables from an earlier scale are stale once the full scale has added seeds."""
    root = tmp_path / "results"
    shutil.copytree(folders["foraging"], root / "foraging")
    path = replays.same_records(root / "foraging")
    pd.read_csv(path).iloc[:1].to_csv(path, index=False)
    monkeypatch.setattr(paper, "all_tables", lambda runs: [])
    paper.write_paper(root, root)
    derived = {path.stem for path in (root / "foraging" / "derived").glob("*.csv")}
    assert derived == {"same_records", "noticeable", "surprise", "explanations"}
    assert len(replays.load_derived(root / "foraging", "same_records")) > 1


def test_surprise_of_full_matches_what_it_saw_while_watching(
    folders: dict[str, Path],
) -> None:
    """Its own replay of the redrawn walks: no learner that only plans differently, no
    ``knows_rule`` beside a forager, and scores that match a second replay by hand."""
    folder = folders["foraging"]
    replays.surprise(folder, workers=2)
    saved = replays.load_derived(folder, "surprise")
    assert set(saved["agent"]) == {"full", "mind_only", "egocentric_true_belief"}
    settings = load_settings(folder)
    steps = settings["run"]["steps_per_episode"]
    learner = make_learner(replays._entry(settings, "full"), settings)
    for episode in (1, 2):
        key = f"1/{episode}"
        world = draw_world(settings, 1, key)
        rng = stream_rng(settings["run"]["root_seed"], key, "expert_actions")
        actions = expert_walk(settings, world, steps, rng)
        seen = watched(world.learner_cue, actions, steps)
        # Carried over from the last episode, it still knows nothing of what the expert wants.
        lived, learner = replay(learner.begin(world.layout), [(None, o) for o in seen])
        assert lived[-1].belief.wants == pytest.approx(0.5)
        told = replay(
            learner.told(world.expert_wants).begin(world.layout), [(None, o) for o in seen]
        )[0]
        for wants, by_hand in (("unknown", lived), ("told", told)):
            row = saved.query(
                "agent == 'full' and seed == 1 and episode == @episode and wants == @wants"
            ).iloc[0]
            assert row["moves_log_score_3"] == pytest.approx(
                sum(step.belief.expert_score for step in by_hand[1:4])
            )
            assert row["map_bits_end"] == pytest.approx(
                np.log2(6 * by_hand[-1].belief.maps[world.contents])
            )
            assert row["moves_log_score_end"] == pytest.approx(
                sum(step.belief.expert_score for step in by_hand[1:])
            )
            assert row["map_bits_3"] == pytest.approx(
                np.log2(6 * by_hand[3].belief.maps[world.contents])
            )
        both = saved.query(
            "agent == 'egocentric_true_belief' and seed == 1 and episode == @episode"
        )
        assert both["map_bits_end"].nunique() == 1  # it keeps to its own assumption


@pytest.mark.parametrize("kind", ["scripted", "smells_food", "ignores_food"])
def test_an_expert_that_follows_a_rule_is_explained_and_scored(tmp_path: Path, kind: str) -> None:
    config = tmp_path / f"expert_{kind}.toml"
    config.write_text(
        f'base = "{CONFIGS / "tiny_foraging.toml"}"\n[expert]\nkind = "{kind}"\n',
        encoding="utf-8",
    )
    folder = run_config(config, scale="smoke", output_root=tmp_path)
    replays.surprise(folder)
    saved = replays.load_derived(folder, "surprise")
    assert set(saved["agent"]) == {"full", "mind_only", "egocentric_true_belief", "knows_rule"}
    settings = load_settings(folder)
    root, accuracy = settings["run"]["root_seed"], settings["expert"]["accuracy"]
    known = saved[(saved["agent"] == "knows_rule") & (saved["wants"] == "told")]
    for row in known.to_dict("records"):
        key = f"{row['seed']}/{row['episode']}"
        world = draw_world(settings, row["seed"], key)
        actions = expert_walk(settings, world, 9, stream_rng(root, key, "expert_actions"))
        with np.errstate(divide="ignore"):
            told = np.log(np.eye(2)[world.expert_wants])
        scores, maps = knows_rule(kind, world.layout, accuracy, told, actions)
        assert row["moves_log_score_3"] == pytest.approx(sum(scores[:3]))
        assert row["moves_log_score_end"] == pytest.approx(sum(scores))
        assert row["map_bits_3"] == pytest.approx(np.log2(6 * maps[2][world.contents]))
        assert row["map_bits_end"] == pytest.approx(np.log2(6 * maps[8][world.contents]))
    if kind == "ignores_food":
        own = saved[saved["agent"] == "knows_rule"]
        assert own[["map_bits_3", "map_bits_end"]].to_numpy() == pytest.approx(0)
    with pytest.raises(ValueError, match="beside a forager"):
        replays.noticeable(folder, "full")


@pytest.mark.parametrize("kind", ["forager", "smells_food", "ignores_food"])
def test_explanations_are_weighed_by_how_well_they_predict(tmp_path: Path, kind: str) -> None:
    """Belief is proportional to the probability each explanation gave all moves so far."""
    config = tmp_path / f"expert_{kind}.toml"
    config.write_text(
        f'base = "{CONFIGS / "tiny_foraging.toml"}"\n[expert]\nkind = "{kind}"\n',
        encoding="utf-8",
    )
    folder = run_config(config, scale="smoke", output_root=tmp_path)
    replays.explanations(folder, workers=2)
    replays.surprise(folder)
    saved = replays.load_derived(folder, "explanations")
    names = [f"belief_{name}" for name in replays.EXPLANATIONS]
    assert saved[names].sum(axis=1).to_numpy() == pytest.approx(1)
    settings = load_settings(folder)
    root, share = settings["run"]["root_seed"], settings["learner"]["unexplained"]
    surprised = replays.load_derived(folder, "surprise").query("agent == 'full'")
    told = surprised[surprised["wants"] == "told"].set_index(["seed", "episode"])
    for seed, rows in saved.groupby("seed"):
        difference = 0.0  # log odds of smelling its food against being like the learner
        for row in rows.to_dict("records"):
            key = f"{seed}/{row['episode']}"
            world = draw_world(settings, seed, key)
            actions = expert_walk(settings, world, 9, stream_rng(root, key, "expert_actions"))
            with np.errstate(divide="ignore"):
                wants = np.log(np.eye(2)[world.expert_wants])
            scores, _ = knows_rule("smells_food", world.layout, 1.0, wants, actions, share)
            difference += sum(scores) - told.loc[(seed, row["episode"]), "moves_log_score_end"]
            odds = np.log(row["belief_smells_food"] / row["belief_same_as_me"])
            assert odds == pytest.approx(difference)


@pytest.mark.parametrize("column", ["contents", "expert_cue", "expert_wants", "expert_survived"])
def test_surprise_refuses_an_evaluator_that_does_not_match_the_walk(
    folders: dict[str, Path], tmp_path: Path, column: str
) -> None:
    folder = tmp_path / "foraging"
    shutil.copytree(folders["foraging"], folder)
    evaluator = pd.read_csv(folder / "evaluator.csv")
    evaluator.loc[0, column] = 1 - evaluator.loc[0, column]
    evaluator.to_csv(folder / "evaluator.csv", index=False)
    with pytest.raises(ValueError, match=f"redrawn {column} disagrees"):
        replays.surprise(folder)


def test_show_lists_every_step(folders: dict[str, Path]) -> None:
    for name in ("foraging", "watching"):
        folder = folders[name]
        steps = load(folder, "steps")
        steps = steps[(steps["agent"] == "full") & (steps["seed"] == 1)]
        table = replays.show(folder, "full", 1).splitlines()
        assert len(table) == 1 + len(steps) + steps["episode"].nunique()


def test_replaying_the_glimpses_gives_the_saved_picks_and_beliefs(
    folders: dict[str, Path],
) -> None:
    """The curious pick is the most informative offer under the replayed belief, ties drawn from
    the run's stream; the belief after the last glimpse is the one the learner foraged with."""
    folder = folders["choosing"]
    settings = load_settings(folder)
    replays.situations(folder, workers=2)
    saved = replays.load_derived(folder, "situations")
    glimpses = load(folder, "glimpses").set_index(["agent", "seed", "glimpse"])
    assert len(saved) == len(glimpses) * settings["choosing"]["maps_offered"]
    for (agent, seed, glimpse), offers in saved.groupby(["agent", "seed", "glimpse"]):
        picked = glimpses.loc[(agent, seed, glimpse), "picked"]
        assert list(offers.loc[offers["picked"] == 1, "offer"]) == [picked]
        if agent != "curious":
            continue
        values = (offers["wants_information"] + offers["cue_information"]).to_numpy()
        ties = np.flatnonzero(values >= values.max() - 1e-12)
        draw = stream_rng(settings["run"]["root_seed"], f"{seed}/{glimpse}", "learner_ties")
        assert ties[int(draw.random() * len(ties))] == picked


def test_foods_are_measured_from_the_start() -> None:
    """Over every map: the distance is between the patches, and foods on one shortest path share a
    first move."""
    seen = set()
    for layout in layouts():
        for contents in range(len(MAPS)):
            foods = replays._foods(layout, contents)
            red, blue = (layout[list(MAPS[contents]).index(food)] for food in (RED, BLUE))
            assert foods["food_distance"] == replays.DISTANCE[red, blue] >= 2
            swapped = int(np.flatnonzero((MAPS == _swap(MAPS[contents])).all(axis=1))[0])
            assert replays._foods(layout, swapped) == foods
            seen.add(foods["different_directions"])
    assert seen == {0, 1}


def _swap(contents: np.ndarray) -> np.ndarray:
    return np.array([{RED: BLUE, BLUE: RED}.get(int(food), int(food)) for food in contents])
