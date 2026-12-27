"""Episodes and runs: pairing, information separation, replay from tables, the rules of choosing."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from social_learning import choosing, episodes, loop, scores
from social_learning.configs import load_config, stream_rng
from social_learning.env import (
    BLUE,
    EAT,
    MAPS,
    RED,
    STAY,
    UP,
    ForagingEnv,
    Observation,
    World,
    layouts,
)
from social_learning.learners import make_learner
from social_learning.runs import Tables, load
from tests.episodes import cells_of, path
from tests.references import grid

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PAPER = sorted((CONFIGS / "paper").glob("*.toml"))
EVERY = PAPER + sorted((CONFIGS / "supplementary").glob("*.toml"))


@pytest.fixture(scope="module")
def smoke(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("results")
    return {
        name: loop.run_config(
            CONFIGS / "tests" / f"tiny_{name}.toml", scale="smoke", output_root=root
        )
        for name in ("foraging", "watching", "choosing")
    }


# ---- Configs ----


def test_frozen_settings_agree_across_the_paper_configs() -> None:
    settings = {path.stem: load_config(path, "full") for path in PAPER}
    for name, config in settings.items():
        assert config["run"]["root_seed"] == settings["foraging"]["run"]["root_seed"]
        assert config["run"]["steps_per_episode"] == config["learner"]["horizon"] == 9
        assert config["run"]["seeds"] == 5000
        assert config["world"] == {"step_cost": 0.08, "food": 4.0, "all_layouts": False}
        assert config["expert"]["precision"] == config["learner"]["precision"] == 25.0
        assert config["learner"]["social_curiosity"] is True
        assert config["learner"]["unexplained"] == 0.01
        assert config["expert"]["horizon"] == (3 if name == "expert_horizon_3" else 9)


@pytest.mark.parametrize(
    "name, expert",
    [
        ("paper/foraging", ("forager", 0.7, 9)),
        ("paper/expert_accuracy_100", ("forager", 1.0, 9)),
        ("paper/expert_horizon_3", ("forager", 0.7, 3)),
        ("paper/expert_smells_food", ("smells_food", 0.7, 9)),
        ("paper/expert_ignores_food", ("ignores_food", 0.7, 9)),
        ("supplementary/expert_scripted", ("scripted", 0.7, 9)),
    ],
)
def test_each_config_has_the_expert_of_its_name(name: str, expert: tuple) -> None:
    settings = load_config(f"configs/{name}.toml", "full")
    found = settings["expert"]
    assert (episodes.expert_kind(settings), found["accuracy"], found["horizon"]) == expert


def test_mind_only_doubts_the_cue_but_not_how_sure_the_expert_is() -> None:
    agents = {a["name"]: a for a in load_config("configs/paper/foraging.toml", "full")["agents"]}
    full, mind = agents["full"], agents["mind_only"]
    assert mind == {**full, "name": "mind_only", "actual_accuracy": pytest.approx(1 / 6)}


def test_the_learners_beside_the_short_planner_are_those_of_foraging() -> None:
    """They are the same, and one more is told that the expert looks 3 steps ahead."""
    found, base = (
        {a["name"]: a for a in load_config(f"configs/paper/{name}.toml", "full")["agents"]}
        for name in ("expert_horizon_3", "foraging")
    )
    told = {**base["full"], "name": "told_look_ahead", "expert_horizon": 3}
    assert found.pop("told_look_ahead") == told
    assert found == {n: base[n] for n in ("full", "true_belief", "egocentric", "no_look_ahead")}


def test_a_glimpsed_expert_is_cued_the_map_it_is_watched_on(monkeypatch) -> None:
    """With a perfect cue it is cued the picked map itself, not another draw."""
    settings = load_config("configs/tests/tiny_choosing.toml", "smoke")
    settings["expert"] = {**settings["expert"], "accuracy": 1.0}
    worlds = []
    walk = choosing.expert_walk
    monkeypatch.setattr(
        choosing,
        "expert_walk",
        lambda s, world, *rest: worlds.append(world) or walk(s, world, *rest),
    )
    loop.simulate(settings, range(4))
    assert len(worlds) > 8
    assert all(world.expert_cue == world.contents for world in worlds)


@pytest.mark.parametrize("path", EVERY, ids=lambda path: path.stem)
def test_smoke_runs_use_other_seeds_than_reported_runs(path: Path) -> None:
    smoke, full = load_config(path, "smoke"), load_config(path, "full")
    assert smoke["run"]["root_seed"] != full["run"]["root_seed"]


# ---- Worlds and pairing ----


def test_foraging_configs_share_layouts_maps_and_preferences() -> None:
    foraging = [load_config(path, "full") for path in EVERY]
    foraging = [s for s in foraging if s["episode"] == "foraging" and not s["world"]["all_layouts"]]
    for key in ("0/1", "3/2", "17/6"):
        worlds = [
            episodes.draw_world(settings, int(key.split("/")[0]), key) for settings in foraging
        ]
        assert len({(w.layout, w.contents, w.expert_wants) for w in worlds}) == 1
        for settings, world in zip(foraging, worlds):
            if settings["expert"]["accuracy"] == 1.0:
                assert world.expert_cue == world.contents


def test_one_uniform_serves_every_accuracy() -> None:
    uniforms = (np.arange(6000) + 0.5) / 6000
    for accuracy in (1 / 6, 0.7, 1.0):
        drawn = np.bincount([episodes.draw_cue(2, accuracy, u) for u in uniforms], minlength=6)
        expected = np.full(6, (1 - accuracy) / 5)
        expected[2] = accuracy
        np.testing.assert_allclose(drawn / 6000, expected, atol=2e-3)
    right = [[episodes.draw_cue(2, r, u) == 2 for u in uniforms] for r in (1 / 6, 0.7)]
    assert all(high or not low for low, high in zip(*right))


# ---- Information separation ----


def test_learners_are_never_handed_a_world() -> None:
    settings = load_config(CONFIGS / "tests" / "tiny_foraging.toml", "smoke")
    for entry in settings["agents"]:
        learner = make_learner(entry, settings)
        for method in ("begin", "prior", "infer_states", "infer_policies", "learn"):
            text = str(inspect.signature(getattr(learner, method)))
            assert "World" not in text
    assert {"contents", "expert_cue", "expert_wants"}.isdisjoint(Observation.__dataclass_fields__)


def test_two_worlds_that_look_the_same_give_the_same_episode() -> None:
    """Changing only what the learner cannot see changes nothing it does before it sees it."""
    settings = load_config(CONFIGS / "tests" / "tiny_foraging.toml", "smoke")
    learner = make_learner(settings["agents"][0], settings).begin(layouts()[3])
    for contents in range(6):
        env = ForagingEnv(layouts()[3], contents, wants=RED, cue=0, steps=1)
        steps, _ = episodes.forage(env, learner, [STAY], stream_rng(1, "x", "learner_actions"))
        assert (
            steps[1].action
            == episodes.forage(
                ForagingEnv(layouts()[3], 0, wants=RED, cue=0, steps=1),
                learner,
                [STAY],
                stream_rng(1, "x", "learner_actions"),
            )[0][1].action
        )


# ---- Runs ----


@pytest.mark.parametrize("name", ["foraging", "watching", "choosing"])
def test_tables_do_not_depend_on_workers(name: str, smoke: dict[str, Path], tmp_path: Path) -> None:
    config = CONFIGS / "tests" / f"tiny_{name}.toml"
    again = loop.run_config(config, scale="smoke", output_root=tmp_path, workers=2)
    for table in smoke[name].glob("*.csv"):
        assert table.read_bytes() == (again / table.name).read_bytes()


def test_an_episode_ends_when_red_is_eaten(smoke: dict[str, Path]) -> None:
    steps, episodes = load(smoke["foraging"], "steps"), load(smoke["foraging"], "episodes")
    last = steps.groupby(["agent", "seed", "episode"]).tail(1)
    ended = last.merge(episodes, on=["agent", "seed", "episode"])
    ate_red = (ended.action == EAT) & (ended.patch == RED)
    assert (ate_red == (ended.survived == 1)).all()
    assert (ended.expert_cell.isna() == ate_red).all()
    assert (ended.loc[~ate_red, "step"] == 9).all()
    assert (ended.steps == ended.step).all()


def test_the_expert_stays_once_it_has_eaten_what_it_wants() -> None:
    settings = load_config(CONFIGS / "tests" / "tiny_foraging.toml", "smoke")
    for seed in range(12):
        world = episodes.draw_world(settings, seed, f"{seed}/1")
        rng = stream_rng(1, str(seed), "expert_actions")
        actions = episodes.expert_walk(settings, world, 9, rng)
        env = ForagingEnv(
            world.layout, world.contents, wants=world.expert_wants, cue=world.expert_cue, steps=9
        )
        env.reset()
        assert len(actions) == 9
        for number, action in enumerate(actions):
            if env.step(action).finished:
                assert actions[number + 1 :] == [STAY] * (8 - number)
                break


def test_before_the_first_check_leaves_out_that_steps_observation() -> None:
    settings = load_config(CONFIGS / "tests" / "tiny_foraging.toml", "smoke")
    world = World(layouts()[0], 1, 1, BLUE, 0)
    learner = make_learner(settings["agents"][0], settings).begin(world.layout)
    env = ForagingEnv(world.layout, world.contents, wants=RED, cue=0, steps=9)
    steps, _ = episodes.forage(env, learner, [STAY] * 9, stream_rng(3, "0", "learner_actions"))
    before, checked = scores.before_first_check(steps)
    first = next(i for i, step in enumerate(steps) if step.observation.patch != 3)
    assert checked and before is steps[first - 1]


def test_right_share_splits_ties() -> None:
    assert scores.right_share(np.array([0.4, 0.4, 0.2]), 0, 1e-9) == 0.5
    assert scores.right_share(np.array([0.4, 0.4, 0.2]), 2, 1e-9) == 0.0
    assert scores.right_share(np.array([0.5, 0.3, 0.2]), 0, 1e-9) == 1.0


# ---- The expert's outcome ----


def walk_to_patch(layout, patch: int) -> list[int]:
    """Actions of a shortest path from the start to a patch."""
    cells = cells_of(layout)
    return [grid.ACTIONS.index(a) for a in path(grid.START, cells[patch])]


@pytest.mark.parametrize("patch", [0, 1, 2])
def test_the_expert_survives_only_by_eating_its_food(patch: int) -> None:
    layout = layouts()[0]
    contents = 0  # red, blue, empty
    there = walk_to_patch(layout, patch)
    cell, crossed = grid.START, []  # a shortest path may cross a nearer patch on its way
    for action in there:
        cell = grid.move(cell, grid.ACTIONS[action])
        if cell in cells_of(layout):
            crossed.append(cells_of(layout).index(cell))
    first = crossed[0]
    for wants in (RED, BLUE):
        world = World(layout, contents, 0, wants, 0)
        eats = scores.expert_outcome(world, [*there, EAT, STAY])
        assert eats == (int(MAPS[contents, patch] == wants), first)
        assert scores.expert_outcome(world, [*there, STAY]) == (0, first)


def test_an_expert_that_reaches_no_patch_has_no_first_patch() -> None:
    world = World(layouts()[0], 0, 0, RED, 0)
    assert scores.expert_outcome(world, [STAY] * 9) == (0, None)
    assert scores.expert_outcome(world, [UP]) == (0, None)


def test_the_evaluator_table_holds_the_experts_outcome(smoke: dict[str, Path]) -> None:
    settings = load_config(CONFIGS / "tests" / "tiny_foraging.toml", "smoke")
    for row in load(smoke["foraging"], "evaluator").itertuples():
        key = f"{row.seed}/{row.episode}"
        world = episodes.draw_world(settings, row.seed, key)
        rng = stream_rng(settings["run"]["root_seed"], key, "expert_actions")
        actions = episodes.expert_walk(settings, world, 9, rng)
        survived, first = scores.expert_outcome(world, actions)
        assert row.expert_survived == survived
        assert (
            np.isnan(row.expert_first_patch) if first is None else row.expert_first_patch == first
        )


# ---- Kinds of expert ----


def tiny_with_expert(name: str, kind: str) -> dict:
    settings = load_config(CONFIGS / "tests" / f"tiny_{name}.toml", "smoke")
    return {**settings, "expert": {**settings["expert"], "kind": kind}}


@pytest.mark.parametrize("kind", episodes.EXPERT_KINDS)
def test_a_run_beside_each_kind_of_expert(kind: str) -> None:
    settings = tiny_with_expert("foraging", kind)
    tables = loop.simulate(settings, range(3))
    assert tables == loop.simulate(settings, range(3))
    has_cue = kind in ("forager", "scripted")
    for row in tables["evaluator"]:
        assert (row["expert_cue"] is not None) == has_cue
        assert row["expert_horizon"] == (9 if kind == "forager" else None)
    for row in tables["episodes"]:
        if row["agent"] == "full":
            assert (row["true_cue_end"] is not None) == has_cue
            assert row["cue_right_end"] is not None

    usual = loop.simulate(tiny_with_expert("foraging", "forager"), range(3))

    def solitary(found, table):
        return [
            {key: value for key, value in row.items() if not key.startswith("expert_")}
            for row in found[table]
            if row["agent"] == "solitary"
        ]

    for table in ("episodes", "steps"):
        assert solitary(tables, table) == solitary(usual, table)


@pytest.mark.parametrize("kind", episodes.EXPERT_KINDS)
def test_choosing_beside_each_kind_of_expert(kind: str) -> None:
    tables: Tables = {"episodes": [], "evaluator": [], "glimpses": []}
    choosing.simulate_choosing_seed(tiny_with_expert("choosing", kind), 0, tables)
    assert (tables["evaluator"][0]["expert_cue"] is None) == (
        kind in ("smells_food", "ignores_food")
    )


def test_an_unknown_kind_of_expert_is_refused() -> None:
    settings = tiny_with_expert("foraging", "guesses")
    with pytest.raises(ValueError, match="unknown kind of expert"):
        loop.simulate(settings, range(1))
    with pytest.raises(ValueError, match="unknown kind of expert"):
        episodes.expert_walk(settings, World(layouts()[0], 0, 0, RED, 0), 9, None)


# ---- Choosing ----


def tiny_choosing() -> dict:
    return load_config(CONFIGS / "tests" / "tiny_choosing.toml", "smoke")


def test_a_watcher_forages_after_each_glimpse_and_the_others_once(smoke: dict[str, Path]) -> None:
    rows = load(smoke["choosing"], "episodes")
    found = rows.groupby(["agent", "seed"]).glimpses.apply(list)
    for (agent, _), glimpses in found.items():
        assert glimpses == ([1, 2, 3] if agent in ("curious", "random_pick") else [0])
    assert set(load(smoke["choosing"], "glimpses").agent) == {"curious", "random_pick"}
    assert not (smoke["choosing"] / "steps.csv").exists()


def test_every_learner_forages_the_same_new_world(smoke: dict[str, Path]) -> None:
    rows = load(smoke["choosing"], "episodes")
    assert (rows.groupby("seed")[["layout", "cue"]].nunique() == 1).all().all()
    settings = tiny_choosing()
    truths = load(smoke["choosing"], "evaluator")
    assert list(truths.seed) == list(range(4))
    for truth in truths.itertuples():
        world = episodes.draw_world(settings, truth.seed, f"{truth.seed}/test")
        assert (truth.contents, truth.expert_cue, truth.expert_wants) == (
            world.contents,
            world.expert_cue,
            world.expert_wants,
        )


def test_every_learner_gets_the_same_expert_moves_and_action_stream(monkeypatch) -> None:
    seen = []

    def spy(env, learner, actions, rng):
        seen.append((env.layout, env.contents, env.cue, tuple(actions), rng.random()))
        return episodes.forage(env, learner, actions, stream_rng(1, "spy", "learner_actions"))

    monkeypatch.setattr(choosing, "forage", spy)
    choosing.simulate_choosing_seed(
        tiny_choosing(), 0, {"episodes": [], "evaluator": [], "glimpses": []}
    )
    assert len(seen) == 9 and len(set(seen)) == 1


def test_the_learner_does_not_know_the_new_map_but_is_told_the_offered_ones() -> None:
    settings = tiny_choosing()
    assert settings["learner"]["accuracy"] == pytest.approx(1 / 6)
    curious = settings["agents"][0]
    learner = make_learner(curious, settings)
    for cue in range(6):
        belief = learner.infer_states(Observation(10, 3, 9, cue=cue), learner.prior())
        np.testing.assert_allclose(belief.maps, 1 / 6)
    tables = {"glimpses": []}
    after = choosing.watch_maps(settings, 0, curious, tables)
    assert all(watcher.model.A[0][cue, cue, 0] == 1 for watcher in after for cue in range(6))


def test_being_told_the_wants_is_being_right_about_them(smoke: dict[str, Path]) -> None:
    rows = load(smoke["choosing"], "episodes")
    told = rows[rows.agent == "told_wants"]
    assert (told.want_right == 1).all() and (told.true_want == 1).all()
    np.testing.assert_allclose(told.true_want_before, 1.0, atol=1e-12)
    never = rows[rows.agent == "never_watched"]
    assert (never.want_right == 0.5).all() and (never.true_want == 0.5).all()
    assert rows.loc[rows.agent == "solitary", ["want_right", "true_want"]].isna().all().all()


def test_offers_are_shared_and_random_pick_differs_only_in_the_pick(
    smoke: dict[str, Path],
) -> None:
    glimpses = load(smoke["choosing"], "glimpses")
    offers = [f"offer_{i}" for i in range(4)]
    assert (glimpses.groupby(["seed", "glimpse"])[offers].nunique() == 1).all().all()
    settings = tiny_choosing()
    for row in glimpses[glimpses.agent == "random_pick"].itertuples():
        uniform = stream_rng(
            settings["run"]["root_seed"], f"{row.seed}/{row.glimpse}", "learner_ties"
        )
        assert row.picked == int(uniform.random() * 4)
    curious, random_pick = (dict(entry) for entry in settings["agents"][:2])
    assert {**random_pick, "name": "curious", "watches": "chosen"} == curious
    # Where the two pick the same map they see the same moves.
    both = glimpses[glimpses.agent == "curious"].merge(
        glimpses[glimpses.agent == "random_pick"], on=["seed", "glimpse"]
    )
    same = both[both.picked_x == both.picked_y]
    for step in (1, 2, 3):
        assert (same[f"expert_action_{step}_x"] == same[f"expert_action_{step}_y"]).all()
