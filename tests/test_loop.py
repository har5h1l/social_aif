"""End-to-end runs on tiny configs: pairing, evaluator separation, resume and scale growth."""

from __future__ import annotations

import filecmp
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

import social_learning.analysis.probes as analysis_probes
import social_learning.loop as loop
import social_learning.probes as probes
from social_learning.envs.foraging import MAPS, cue_probability, draw_cues
from social_learning.runs import finished_runs, read_table, stream_rng

ROOT = Path(__file__).resolve().parents[1]
TINY = {
    "world": ROOT / "configs/tests/world_tiny.toml",
    "preference": ROOT / "configs/tests/preference_tiny.toml",
}
TRUTH = {
    "true_w",
    "true_kappa",
    "true_regime",
    "expert_rule",
    "expert_option",
    "map",
    "cues",
    "expert_preference",
    "regret",
    "expert_position",
    "expert_map_mass",
    "oracle_utility",
    "expert_ate",
    "raw_expert_observation",
    "false_belief",
    "expert_record",
    "log_score",
    "oracle_log_score",
}


@pytest.fixture(scope="module")
def tiny_runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    return {
        name: loop.run_config(path, scale="smoke", output_root=out) for name, path in TINY.items()
    }


@pytest.mark.parametrize("name", ["world", "preference"])
def test_every_run_finishes_and_truth_stays_in_the_evaluator(tiny_runs, name):
    folder = tiny_runs[name]
    assert len(finished_runs(folder)) == 2 * len(
        loop.load_config(TINY[name], scale="smoke")["agents"]
    )
    for table in ("steps", "episodes"):
        rows = read_table(folder, table)
        assert rows and not TRUTH & set(rows[0])
    scored = {"world": "regret", "preference": "log_score"}[name]
    assert scored in set(read_table(folder, "evaluator")[0])


@pytest.mark.parametrize("name", ["world", "preference"])
def test_agents_of_a_seed_share_episodes_and_expert_schedule(tiny_runs, name):
    shared = {}
    keys = (
        ("expert_present", "red_depth", "blue_depth")
        if name == "preference"
        else ("expert_present",)
    )
    for row in read_table(tiny_runs[name], "episodes"):
        signature = tuple(row.get(k) for k in keys)
        assert shared.setdefault((row["seed"], row["episode"]), signature) == signature
    truth = {}
    for row in read_table(tiny_runs[name], "evaluator"):
        if row["step"] == "":
            key = (row["seed"], row["episode"])
            value = (
                row.get("map"),
                row.get("true_w"),
                row.get("expert_option"),
                row.get("expert_preference"),
            )
            assert truth.setdefault(key, value) == value


def test_kill_and_resume_gives_identical_tables(tmp_path, monkeypatch):
    clean = loop.run_config(TINY["preference"], scale="smoke", output_root=tmp_path / "clean")
    real = loop.simulate_preference_run
    calls = []

    def interrupt_third(config, task):
        calls.append(task.run_id)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(config, task)

    monkeypatch.setattr(loop, "simulate_preference_run", interrupt_third)
    with pytest.raises(KeyboardInterrupt):
        loop.run_config(TINY["preference"], scale="smoke", output_root=tmp_path / "resumed")
    monkeypatch.setattr(loop, "simulate_preference_run", real)
    resumed = loop.run_config(TINY["preference"], scale="smoke", output_root=tmp_path / "resumed")
    assert finished_runs(resumed) == finished_runs(clean)
    for run in finished_runs(clean):
        for table in ("steps.csv", "episodes.csv", "evaluator.csv"):
            assert filecmp.cmp(
                clean / "runs" / run / table, resumed / "runs" / run / table, shallow=False
            )


@pytest.mark.parametrize("name", ["world", "preference"])
def test_parallel_runs_give_the_serial_tables(tiny_runs, tmp_path, name):
    parallel = loop.run_config(TINY[name], scale="smoke", output_root=tmp_path, workers=2)
    serial = tiny_runs[name]
    assert finished_runs(parallel) == finished_runs(serial)
    for run in finished_runs(serial):
        for table in ("steps.csv", "episodes.csv", "evaluator.csv"):
            assert filecmp.cmp(
                serial / "runs" / run / table, parallel / "runs" / run / table, shallow=False
            )


def test_larger_scale_adds_runs_and_a_changed_config_is_refused(tmp_path):
    text = (
        TINY["preference"]
        .read_text()
        .replace("[scale.pilot]\nruns = 10", "[scale.pilot]\nruns = 1\nepisodes_per_run = 3")
    )
    text = text.replace("[scale.full]\nruns = 100", "[scale.full]\nruns = 2\nepisodes_per_run = 3")
    config = tmp_path / "configs" / "paper" / "preference_learning" / "grow.toml"
    config.parent.mkdir(parents=True)
    config.write_text(text)
    folder = loop.run_config(config, scale="pilot", output_root=tmp_path)
    assert folder == tmp_path / "paper" / "data" / "preference_learning" / "grow"
    first = set(finished_runs(folder))
    assert loop.run_config(config, scale="full", output_root=tmp_path) == folder
    assert first < set(finished_runs(folder))
    config.write_text(text.replace("wait_cost = 0.02", "wait_cost = 0.03"))
    with pytest.raises(ValueError, match="different config"):
        loop.run_config(config, scale="full", output_root=tmp_path)


def test_named_streams_keep_the_original_derivation():
    key = "v1|7|seed0|ties".encode()
    expected = np.random.default_rng(
        int.from_bytes(hashlib.sha256(key).digest()[:16], "little")
    ).random()
    assert stream_rng(7, "seed0", "ties").random() == expected


def test_preference_step_limit_must_make_running_out_of_time_negligible(tmp_path):
    main = (ROOT / "configs/paper/preference_learning/main.toml").read_text()
    assert loop.preference_settings(
        loop.load_config(ROOT / "configs/paper/preference_learning/stochastic.toml", scale="smoke")
    )
    old = tmp_path / "old_stochastic.toml"
    old.write_text(
        main.replace("steps_per_episode = 20", "steps_per_episode = 8")
        .replace("learner_rho = 1.0", "learner_rho = 0.6")
        .replace("expert_rho = 1.0", "expert_rho = 0.6")
    )
    with pytest.raises(ValueError, match="too short"):
        loop.preference_settings(loop.load_config(old, scale="smoke"))
    # Three steps reach depth 3 at rho = 1, but not after spending one step waiting.
    tight = tmp_path / "tight.toml"
    tight.write_text(
        TINY["preference"].read_text().replace("steps_per_episode = 8", "steps_per_episode = 3")
    )
    with pytest.raises(ValueError, match="after waiting"):
        loop.preference_settings(loop.load_config(tight, scale="smoke"))


def test_records_are_scored_on_every_present_episode_and_only_there(tiny_runs):
    episodes = {
        (r["run_id"], r["episode"]): r["expert_present"]
        for r in read_table(tiny_runs["preference"], "episodes")
    }
    rows = [r for r in read_table(tiny_runs["preference"], "evaluator") if r["step"] == ""]
    for row in rows:
        present = episodes[(row["run_id"], row["episode"])] == "True"
        assert (row["log_score"] != "") == present
        if present:
            assert float(row["log_score"]) <= 0 and float(row["oracle_log_score"]) <= 0
    world = [r for r in read_table(tiny_runs["world"], "evaluator") if r["step"] == ""]
    assert all(r["regret"] != "" for r in world)


def test_equal_decision_laws_match_on_every_expert_absent_episode(tmp_path):
    """Ties are keyed by episode: learners whose decisions coincide without the expert pick
    the same actions on every expert-absent episode, whatever happened before."""
    text = TINY["world"].read_text().replace("p_expert = 1.0", "p_expert = 0.5")
    text = text.replace("episodes_per_run = 3", "episodes_per_run = 6")
    config = tmp_path / "absent.toml"
    config.write_text(text)
    folder = loop.run_config(config, scale="smoke", output_root=tmp_path)
    actions: dict[tuple[str, str], dict[str, list[str]]] = {}
    for row in read_table(folder, "steps"):
        if row["schedule"] == "absent" and row["agent"] != "copier":
            key = (row["seed"], row["episode"])
            actions.setdefault(key, {}).setdefault(row["agent"], []).append(row["action"])
    assert actions
    for by_agent in actions.values():
        assert len({tuple(a) for a in by_agent.values()}) == 1


def test_world_copier_waits_at_the_hub_then_follows_the_expert(tiny_runs):
    rows = [r for r in read_table(tiny_runs["world"], "steps") if r["agent"] == "copier"]
    present = [r for r in rows if r["schedule"] != "absent"]
    assert present
    for row in present:
        if int(row["step"]) == 1:
            assert int(row["position"]) == 0
    first_moves = {
        (r["seed"], r["episode"]): int(r["position"]) for r in present if int(r["step"]) == 2
    }
    experts = {
        (r["seed"], r["episode"]): r["expert_position"]
        for r in read_table(tiny_runs["world"], "evaluator")
        if r.get("step") not in (None, "") and int(r["step"]) == 1 and r["agent"] == "copier"
    }
    followed = [
        int(experts[k]) == p for k, p in first_moves.items() if experts.get(k) not in (None, "", 0)
    ]
    assert followed and np.mean(followed) > 0.5  # the 1% channel noise can mislead it


def test_expert_leaves_episodes_end_social_observation(tiny_runs):
    rows = read_table(tiny_runs["world"], "steps")
    leaves = [r for r in rows if r["schedule"] == "leaves"]
    assert leaves
    for row in leaves:
        after = int(row["step"]) > 1  # leave_after = 1 in the tiny config
        assert (row["expert_observation"] == "ABSENT") == after


def _variant(tmp_path, name, base, replacements):
    text = TINY[base].read_text()
    for old, new in replacements:
        assert old in text
        text = text.replace(old, new)
    path = tmp_path / f"{name}.toml"
    path.write_text(text)
    return path


def _world_with_agents(tmp_path, name, agents, world_extra=""):
    base = TINY["world"].read_text()
    head = base[: base.index("[[agents]]")].replace("p_expert = 1.0", "p_expert = 0.5")
    head = head.replace("cue_accuracy = 0.8\n", "cue_accuracy = 0.8\n" + world_extra)
    path = tmp_path / f"{name}.toml"
    path.write_text(head + agents)
    return path


OWN_CUE_AGENTS = """[[agents]]
name = "aif_baseline"
kind = "aif_baseline"
alpha = 1.0
beta = 0.0

[[agents]]
name = "aif_baseline_q0.95"
kind = "aif_baseline"
alpha = 1.0
beta = 0.0
own_cue_accuracy = 0.95

[[agents]]
name = "copier_q0.95"
kind = "copier"
alpha = 1.0
own_cue_accuracy = 0.95
"""


def test_own_cues_reach_only_the_learner_that_declares_them_and_set_its_start(tmp_path):
    folder = loop.run_config(
        _world_with_agents(tmp_path, "own_cues", OWN_CUE_AGENTS),
        scale="smoke",
        output_root=tmp_path,
    )
    root = int(loop.load_config(TINY["world"], scale="smoke")["run"]["root_seed"])
    maps = {
        (r["seed"], r["episode"]): tuple(json.loads(r["map"]))
        for r in read_table(folder, "evaluator")
        if r["step"] == ""
    }
    for row in read_table(folder, "episodes"):
        if row["agent"] == "aif_baseline":
            assert "own_cues" not in row or row["own_cues"] == ""
            continue
        key = f"seed{row['seed']}:episode{row['episode']}"
        map_ = maps[(row["seed"], row["episode"])]
        cues = draw_cues(map_, stream_rng(root, key, "learner_cues"), 0.95)
        assert json.loads(row["own_cues"]) == list(cues)
        likelihood = np.array([cue_probability(m, cues, 0.95) for m in MAPS])
        expected = likelihood / likelihood.sum()
        assert json.loads(row["initial_map_marginal"]) == pytest.approx(expected, abs=1e-12)


def test_learners_without_own_cues_are_unchanged_by_learners_with_them(tiny_runs, tmp_path):
    folder = loop.run_config(
        _world_with_agents(tmp_path, "own_cues", OWN_CUE_AGENTS),
        scale="smoke",
        output_root=tmp_path,
    )
    only_baseline = "[[agents]]" + OWN_CUE_AGENTS.split("[[agents]]")[1]
    plain = loop.run_config(
        _world_with_agents(tmp_path, "plain", only_baseline), scale="smoke", output_root=tmp_path
    )
    for table in ("steps", "episodes", "evaluator"):
        assert [r for r in read_table(folder, table) if r["agent"] == "aif_baseline"] == [
            r for r in read_table(plain, table) if r["agent"] == "aif_baseline"
        ]


RELIABILITY_AGENTS = """[[agents]]
name = "equal"
kind = "preference_inferred"
alpha = 1.0
beta = 1.0

[[agents]]
name = "given"
kind = "preference_inferred"
alpha = 1.0
beta = 1.0
reliability = "given"

[[agents]]
name = "inferred"
kind = "preference_inferred"
alpha = 1.0
beta = 1.0
reliability = "inferred"
"""
VARIED = "expert_cue_accuracies = [0.6, 0.8, 0.95]\n"


def test_expert_cue_accuracy_is_drawn_per_seed_known_to_the_expert_and_kept_from_learners(
    tmp_path,
):
    path = _world_with_agents(tmp_path, "reliability", RELIABILITY_AGENTS, VARIED)
    folder = loop.run_config(path, scale="smoke", output_root=tmp_path)
    config = loop.load_config(path, scale="smoke")
    root = int(config["run"]["root_seed"])
    for table in ("steps", "episodes"):
        assert "expert_cue_accuracy" not in read_table(folder, table)[0]
    for row in read_table(folder, "evaluator"):
        if row["step"] != "":
            continue
        expert = loop.expert_of(root, int(row["seed"]), config)
        assert float(row["expert_cue_accuracy"]) == expert["cue_accuracy"]
        key = f"seed{row['seed']}:episode{row['episode']}"
        map_ = tuple(json.loads(row["map"]))
        cues = draw_cues(map_, stream_rng(root, key, "cues"), expert["cue_accuracy"])
        assert json.loads(row["cues"]) == list(cues)
    episodes = read_table(folder, "episodes")
    inferred = [r for r in episodes if r["agent"] == "inferred"]
    assert all(sum(json.loads(r["p_expert_accuracy"])) == pytest.approx(1.0) for r in inferred)
    assert all(r.get("p_expert_accuracy", "") == "" for r in episodes if r["agent"] != "inferred")


def test_equal_reliability_at_the_nominal_accuracy_reproduces_the_fixed_world(tmp_path):
    varied = loop.load_config(
        _world_with_agents(tmp_path, "varied", RELIABILITY_AGENTS, VARIED), scale="smoke"
    )
    fixed = loop.load_config(
        _world_with_agents(tmp_path, "fixed", RELIABILITY_AGENTS), scale="smoke"
    )
    root = int(varied["run"]["root_seed"])
    seed = next(s for s in range(50) if loop.expert_of(root, s, varied)["cue_accuracy"] == 0.8)
    for agent in varied["agents"][:2]:  # equal, and given (told 0.8)
        a = loop.simulate_world_run(varied, loop.RunTask(agent, seed)).tables
        b = loop.simulate_world_run(fixed, loop.RunTask(varied["agents"][0], seed)).tables
        for table in ("steps", "episodes"):
            strip = lambda rows: [
                {k: v for k, v in r.items() if k not in ("agent", "run_id")} for r in rows
            ]  # noqa: E731,E501
            assert strip(a[table]) == strip(b[table])


def test_world_agent_fields_and_reliability_are_checked():
    settings = loop.world_settings(loop.load_config(TINY["world"], scale="smoke"))
    with pytest.raises(ValueError, match="unknown world-learning agent fields"):
        loop.world_learner({"kind": "aif_baseline", "trust": 1.0}, settings)
    with pytest.raises(ValueError, match="no expert cue accuracy"):
        loop.world_learner({"kind": "true_belief", "reliability": "inferred"}, settings)
    learner = loop.world_learner({"kind": "preference_inferred", "reliability": "given"}, settings)
    with pytest.raises(ValueError, match="given cue accuracy"):
        learner.start_episode(expert_steps=1, tie_rng=np.random.default_rng(0))


@pytest.mark.parametrize("rule", ["expert", "independent"])
def test_task_value_is_evaluator_only_and_scores_what_the_learner_ate(tmp_path, rule):
    path = _variant(
        tmp_path,
        f"acquisition_{rule}",
        "preference",
        [("observation_noise = 0.0", f'observation_noise = 0.0\ntask_value = "{rule}"')],
    )
    folder = loop.run_config(path, scale="smoke", output_root=tmp_path)
    for table in ("steps", "episodes"):
        assert not {"task_w", "task_kappa", "task_utility"} & set(read_table(folder, table)[0])
    episodes = {(r["run_id"], r["episode"]): r for r in read_table(folder, "episodes")}
    for row in read_table(folder, "evaluator"):
        if row["step"] != "":
            continue
        if rule == "expert":
            assert (row["task_w"], row["task_kappa"]) == (row["true_w"], row["true_kappa"])
        episode = episodes[(row["run_id"], row["episode"])]
        food = {"red": float(row["task_w"]), "blue": 1 - float(row["task_w"])}
        expected = (
            food.get(episode["ate"], 0.0)
            - float(row["task_kappa"]) * int(episode["moves"])
            - 0.02 * (episode["waited"] == "True")
        )
        assert float(row["task_utility"]) == pytest.approx(expected)
        assert float(row["task_regret"]) == pytest.approx(
            float(row["oracle_task_utility"]) - expected
        )


def test_retained_and_reset_arms_share_streams_and_start_from_their_knowledge(tiny_runs):
    folder = probes.run_retained(tiny_runs["world"], checkpoints=(1, 3))
    assert finished_runs(folder)
    trained = {
        (r["run_id"], int(r["episode"]) + 1): float(r["p_expert_red"])
        for r in read_table(tiny_runs["world"], "episodes")
    }
    evaluator = read_table(folder, "evaluator")
    maps = {(r["run_id"], r["checkpoint"], r["arm"], r["episode"]): r["map"] for r in evaluator}
    for row in read_table(folder, "episodes"):
        expected = (
            trained[(row["run_id"], int(row["checkpoint"]))] if row["arm"] == "retained" else 0.5
        )
        assert float(row["start_p_expert_red"]) == expected
        assert row["schedule"] == "present"
        key = (row["run_id"], row["checkpoint"], row["arm"], row["episode"])
        assert maps[key] == maps[(row["run_id"], "1", "reset", row["episode"])]
    reset = [r for r in read_table(folder, "steps") if r["arm"] == "reset"]
    by_checkpoint = {
        c: [
            (r["run_id"], r["episode"], r["step"], r["action"])
            for r in reset
            if r["checkpoint"] == c
        ]
        for c in ("1", "3")
    }
    assert by_checkpoint["1"] == by_checkpoint["3"]  # reset arms are the same evaluation


def test_first_action_arms_share_streams_and_the_actual_arm_reproduces_the_episode(tmp_path):
    path = tmp_path / "first.toml"
    text = TINY["world"].read_text()
    text = text[: text.index("[[agents]]")].replace("p_leaves = 0.5", "p_leaves = 0.0")
    text = text.replace("steps_per_episode = 3", "steps_per_episode = 4")
    path.write_text(
        text + '[[agents]]\nname = "preference_inferred"\nkind = "preference_inferred"\n'
        "alpha = 0.0\nbeta = 0.0\n"
    )
    trained = loop.run_config(path, scale="smoke", output_root=tmp_path)
    folder = probes.run_first_action(trained, ["preference_inferred"], episodes=(0, 1, 2))
    saved = {(r["run_id"], r["episode"]): r for r in read_table(trained, "episodes")}
    first = {
        (r["run_id"], r["episode"]): int(r["action"])
        for r in read_table(trained, "steps")
        if r["step"] == "1"
    }
    arms: dict = {}
    for row in read_table(folder, "episodes"):
        arms.setdefault((row["run_id"], row["episode"]), {})[row["arm"]] = row
    assert arms and all(set(pair) == {"wait", "move"} for pair in arms.values())
    for key, pair in arms.items():
        assert int(pair["wait"]["forced_action"]) == 0
        assert int(pair["move"]["forced_action"]) != 0
        assert int(pair["wait"]["actual_first_action"]) == first[key]
        for arm in pair.values():
            if int(arm["forced_action"]) == first[key]:
                assert arm["utility"] == saved[key]["utility"]
    maps = {}
    for row in read_table(folder, "evaluator"):
        if row["step"] == "":
            maps.setdefault((row["run_id"], row["episode"]), set()).add(row["map"])
    assert all(len(m) == 1 for m in maps.values())
    rows = analysis_probes.first_action_contrasts(folder)
    assert rows and all(r["reproduction_mismatches"] == 0 for r in rows)


def _nearest_food_episode(layout, key):
    config = loop.load_config(TINY["preference"], scale="smoke")
    settings = loop.preference_settings(config)
    return loop.PreferenceEpisode(settings, loop.graph((3, 3)), layout, 7, key, "nearest_food")


@pytest.mark.parametrize("red,blue,option", [(1, 3, "red"), (3, 2, "blue"), (2, 1, "blue")])
def test_nearest_food_expert_picks_the_nearer_food_on_hand_built_layouts(red, blue, option):
    for index in range(20):
        episode = _nearest_food_episode(loop.pref.Layout(red, blue), f"seed0:episode{index}")
        assert episode.expert_option(None) == option
        record = {"red": 0, "blue": 1}[option]
        assert episode.true_record_law(None)[record] == pytest.approx(1.0)


def test_nearest_food_expert_splits_equal_depths_on_its_own_stream():
    choices = [
        _nearest_food_episode(loop.pref.Layout(2, 2), f"seed0:episode{index}").expert_option(None)
        for index in range(400)
    ]
    assert set(choices) == {"red", "blue"}
    assert abs(choices.count("red") / len(choices) - 0.5) < 0.1
    again = _nearest_food_episode(loop.pref.Layout(2, 2), "seed0:episode3").expert_option(None)
    assert again == choices[3]


def test_nearest_food_expert_has_no_true_preference_and_learners_are_not_told(tmp_path):
    path = _variant(
        tmp_path,
        "nearest_food",
        "preference",
        [("[expert]\n", '[expert]\nrule = "nearest_food"\n')],
    )
    folder = loop.run_config(path, scale="smoke", output_root=tmp_path)
    for table in ("steps", "episodes"):
        assert not TRUTH & set(read_table(folder, table)[0])
    episodes = {(r["run_id"], r["episode"]): r for r in read_table(folder, "episodes")}
    rows = [r for r in read_table(folder, "evaluator") if r["step"] == ""]
    for row in rows:
        assert row["expert_rule"] == "nearest_food"
        assert row["true_w"] == row["true_kappa"] == row["true_regime"] == ""
        episode = episodes[(row["run_id"], row["episode"])]
        if row["expert_option"]:
            red, blue = int(episode["red_depth"]), int(episode["blue_depth"])
            nearer = {"red", "blue"} if red == blue else {"red" if red < blue else "blue"}
            assert row["expert_option"] in nearer


def test_unknown_expert_rule_and_expert_task_value_without_preference_are_refused(tmp_path):
    path = _variant(tmp_path, "bad", "preference", [("[expert]\n", '[expert]\nrule = "nearest"\n')])
    with pytest.raises(ValueError, match="unknown expert rule"):
        loop.run_config(path, scale="smoke", output_root=tmp_path)
    config = loop.load_config(TINY["preference"], scale="smoke")
    config["world"]["task_value"] = "expert"
    with pytest.raises(ValueError, match="needs an expert with a preference"):
        loop.task_value_of(config, None, 1, "seed0")


FLOAT = re.compile(r"-?(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][-+]?\d+)?")


def _rounded(match: re.Match[str]) -> str:
    value = float(match.group())
    return "0" if abs(value) < 1e-12 else f"{value:.12g}"


def table_digest(folder: str | Path) -> str:
    """SHA-256 of a run set's steps, episodes and evaluator tables, with every decimal number
    (also inside JSON cells) rounded to 12 significant digits and |x| < 1e-12 written as 0.
    Different CPUs round some information columns differently in the last bit (up to 4.4e-16
    between the M3 server and an M4 laptop), so raw bytes are not comparable across machines;
    text and integer fields are hashed exactly."""
    digest = hashlib.sha256()
    for run in finished_runs(folder):
        for table in ("steps", "episodes", "evaluator"):
            text = (Path(folder) / "runs" / run / f"{table}.csv").read_text()
            digest.update(FLOAT.sub(_rounded, text).encode())
    return digest.hexdigest()


def test_existing_preference_tables_are_unchanged_by_the_expert_rule(tiny_runs):
    """Anchor: the tiny preference tables equal those made before the expert rule existed (code
    b6ea4698), up to float rounding. A deliberate change to the preference law must update this
    digest."""
    assert table_digest(tiny_runs["preference"]) == (
        "f37328cce90f7897e681e7966692330009978363e1eb1a39cd5f10282af58418"
    )


def test_existing_world_tables_are_unchanged_by_own_cues_and_reliability(tiny_runs):
    """Anchor: the tiny world tables equal those of code b6ea4698 (before learners' own cues and
    the expert cue-accuracy axis existed), up to float rounding. A deliberate change to the world
    law must update this digest."""
    assert table_digest(tiny_runs["world"]) == (
        "862a362703774467d80511e993f4264a1cfb2cc23e3e162a62b5339b55ca486a"
    )


def test_results_folder_follows_the_label_and_the_scale(tmp_path):
    labelled = ROOT / "configs/diagnostics/world_learning/shared_goal.toml"
    assert loop.results_folder(loop.load_config(labelled, scale="full"), tmp_path) == (
        tmp_path / "diagnostics" / "data" / "world_learning" / "shared_goal"
    )
    assert loop.results_folder(loop.load_config(labelled, scale="smoke"), tmp_path) == (
        tmp_path / "smoke" / "world_learning" / "shared_goal"
    )
    with pytest.raises(ValueError, match="configs/<label>"):
        loop.results_folder(loop.load_config(TINY["world"], scale="pilot"), tmp_path)
    misplaced = tmp_path / "configs" / "paper" / "preference_learning" / "world.toml"
    misplaced.parent.mkdir(parents=True)
    misplaced.write_text(TINY["world"].read_text())
    with pytest.raises(ValueError, match="realization is world_learning"):
        loop.load_config(misplaced, scale="smoke")


def test_every_config_sits_under_a_label_and_its_realization():
    for path in (ROOT / "configs").rglob("*.toml"):
        config = loop.load_config(path, scale="smoke")
        if path.parent.name == "tests":
            assert config["label"] is None
        else:
            assert path.relative_to(ROOT / "configs").parts[:2] == (
                config["label"],
                config["realization"],
            )
