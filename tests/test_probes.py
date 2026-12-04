"""Hedging and horizon probes: smoke runs on a tiny world, and replays of decisions saved in
earlier full re-plans (skipped when the full results folders are absent)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import social_learning.analysis.probes as analysis_probes
import social_learning.loop as loop
import social_learning.probes as probes
from social_learning.loop import RunTask
from social_learning.runs import Results, finished_runs, read_table, stream_rng

ROOT = Path(__file__).resolve().parents[1]
AGENT = "preference_inferred"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A tiny trained folder with in-arm waits: 5 steps, 12 episodes, 10 runs, no leaving."""
    out = tmp_path_factory.mktemp("probes")
    text = (ROOT / "configs/tests/world_tiny.toml").read_text()
    text = text[: text.index("[[agents]]")]
    for old, new in (
        ("p_leaves = 0.5", "p_leaves = 0.0"),
        ("steps_per_episode = 3", "steps_per_episode = 5"),
        ("episodes_per_run = 3", "episodes_per_run = 12"),
        ("runs = 2\n", "runs = 10\n"),
    ):
        text = text.replace(old, new, 1)
    path = out / "waits.toml"
    path.write_text(text + f'[[agents]]\nname = "{AGENT}"\nkind = "{AGENT}"\n')
    return loop.run_config(path, scale="smoke", output_root=out)


def test_hedging_replans_sampled_waits_and_rebuilds_the_saved_values(trained):
    steps = (2, 3, 4)
    sample = probes.hedging_sample(trained, [AGENT], steps=steps, per_cell=2)
    assert sample and sample == probes.hedging_sample(trained, [AGENT], steps=steps, per_cell=2)
    folder = probes.run_hedging(trained, [AGENT], steps=steps, per_cell=2)
    assert folder == trained / "probes" / "hedging"
    manifest = Results(folder).manifest
    assert manifest["settings"]["probe"]["kind"] == "hedging"
    assert manifest["settings"]["probe"]["trained_folder"] == trained.name
    assert set(finished_runs(folder)) == set(sample)
    saved = {(r["run_id"], r["episode"], r["step"]): r for r in read_table(trained, "steps")}
    rows = read_table(folder, "replans")
    assert sorted((r["run_id"], int(r["episode"]), int(r["step"])) for r in rows) == sorted(
        (run, episode, step) for run, found in sample.items() for episode, step in found
    )
    for row in rows:
        step = int(row["step"])
        assert row["expert_goal"] == "blue"
        assert float(row["rebuild_max_abs_diff"]) <= analysis_probes.REBUILT
        assert int(row["full_horizon"]) == 5 - step + 1  # the rest of the episode
        assert int(row["loop_horizon"]) == min(2, int(row["full_horizon"]))
        before = saved[(row["run_id"], row["episode"], str(step - 1))]
        decision = saved[(row["run_id"], row["episode"], str(step))]
        assert decision["action"] == before["position"] == row["position"]  # an in-arm wait
        assert json.loads(row["values_loop"]) == json.loads(decision["action_values"])
    results = analysis_probes.hedging_replans(folder)
    assert {r["expert_belief"] for r in results} >= {"all"}
    assert all(r["excluded_rebuild"] == 0 for r in results)
    for r in results:
        assert r["wait_wins_loop"] <= r["decisions"] and r["move_wins_full"] <= r["decisions"]
    before = {
        run: (folder / "runs" / run / "done.json").read_text() for run in finished_runs(folder)
    }
    assert probes.run_hedging(trained, [AGENT], steps=steps, per_cell=2) == folder  # resume
    assert before == {
        run: (folder / "runs" / run / "done.json").read_text() for run in finished_runs(folder)
    }
    summary = analysis_probes.write_probe(folder)
    assert "Hedging" in summary.read_text()


def test_hedging_sample_uses_a_named_stream_and_takes_at_most_per_cell(trained):
    everything = probes.hedging_sample(trained, [AGENT], steps=(2, 3, 4), per_cell=10**6)
    few = probes.hedging_sample(trained, [AGENT], steps=(2, 3, 4), per_cell=1)
    count = lambda sample: sum(len(v) for v in sample.values())  # noqa: E731
    assert count(few) < count(everything)
    assert all(set(found) <= set(everything[run]) for run, found in few.items())
    root = int(Results(trained).manifest["settings"]["run"]["root_seed"])
    first = stream_rng(root, f"hedging:{AGENT}:step2:false0", "sample").random()
    again = stream_rng(root, f"hedging:{AGENT}:step2:false0", "sample").random()
    assert first == again


def test_in_arm_wait_counts_match_a_direct_count_of_the_saved_steps(trained):
    patches = set(loop.world_settings(Results(trained).manifest["settings"]).graph.patches)
    blue = {
        (r["run_id"], r["episode"])
        for r in read_table(trained, "evaluator")
        if r["step"] == "" and r["expert_preference"] == "blue"
    }
    waits = 0
    position: dict[tuple[str, str], int] = {}
    for r in read_table(trained, "steps"):
        key = (r["run_id"], r["episode"])
        before = position.get(key, 0)
        if key in blue and before != 0 and before not in patches and int(r["action"]) == before:
            waits += 1
        position[key] = int(r["position"])
    episodes = sum(
        1 for r in read_table(trained, "episodes") if (r["run_id"], r["episode"]) in blue
    )
    counted = {r["expert_belief"]: r for r in analysis_probes.in_arm_wait_counts(trained)}["all"]
    assert counted["episodes"] == episodes
    assert (counted["waits_short"] + counted["waits_full"]) * episodes == pytest.approx(waits)
    by_step = analysis_probes.in_arm_wait_steps(trained)
    assert sum(r["waits"] for r in by_step) == waits


def test_horizon_replans_step_one_at_each_look_ahead_and_weight_pair(trained):
    states = probes.horizon_states(trained, [AGENT], late=2)
    assert states and all(
        s["episode"] >= 2 and 0 <= s["quantile_rank"] < s["group_size"]
        for found in states.values()
        for s in found
    )
    folder = probes.run_horizon(trained, [AGENT], late=2)
    assert folder == trained / "probes" / "horizon"
    probe = Results(folder).manifest["settings"]["probe"]
    assert probe["horizons"] == [2, 5] and probe["kind"] == "horizon"
    rows = read_table(folder, "decisions")
    picked = sum(len(found) for found in states.values())
    assert len(rows) == picked * 2 * 2  # weights (own, 0/0) times look-aheads
    saved = {
        (r["run_id"], r["episode"]): json.loads(r["action_values"])
        for r in read_table(trained, "steps")
        if r["step"] == "1"
    }
    for row in rows:
        values = json.loads(row["values"])
        wait, move = values[0], max(v for v in values[1:] if v is not None)
        assert float(row["wait_minus_move"]) == pytest.approx(wait - move)
        own = (float(row["alpha"]), float(row["beta"])) == (1.0, 1.0)
        if own and row["horizon"] == "2":  # the loop's look-ahead: the saved values
            assert values == saved[(row["run_id"], row["episode"])]
            assert float(row["saved_max_abs_diff"]) <= analysis_probes.REBUILT
        else:
            assert row["saved_max_abs_diff"] == ""
    contrasts = analysis_probes.horizon_contrasts(folder)
    assert {(r["alpha"], r["beta"], r["horizon"]) for r in contrasts} == {
        (a, a, h) for a in (0.0, 1.0) for h in (2, 5)
    }
    assert "Horizon" in analysis_probes.write_probe(folder).read_text()


def test_horizon_states_share_one_pick_when_kept_probabilities_are_equal(trained):
    states = probes.horizon_states(trained, [AGENT], quantiles=(0.0, 0.5, 1.0), late=2)
    picks = [s["picks"] for found in states.values() for s in found]
    assert picks and all(1 <= p <= 3 for p in picks)


def test_probes_refuse_an_agent_the_folder_does_not_have(trained):
    with pytest.raises(ValueError, match="no agents"):
        probes.hedging_sample(trained, ["not_an_agent"])


# ---- Replays of decisions from the full re-plans ----

MAIN = ROOT / "results/paper/data/world_learning/main"
BONUS_OFF = ROOT / "results/paper/data/world_learning/longer_episodes_bonus_off"
HEDGING_VALUES = [0.4199577671902196, None, None, None, None, None, None]
HEDGING_VALUES += [0.44809065342678833, 0.432963427599521, None]


@pytest.mark.skipif(not BONUS_OFF.exists(), reason="full results folder absent")
@pytest.mark.parametrize("run,episode,false", [(6, 13, False), (4, 38, True)])
def test_hedging_replay_equals_the_saved_full_replan(run, episode, false):
    """Two step-6 waits of ``preference_inferred_a0_b0`` (12-step episodes, look-ahead 6 then 7),
    values from the earlier offline re-plan (``replan_56.csv``): rebuilt values equal the saved
    root values and the look-ahead-7 gap is the one then recorded."""
    config = Results(BONUS_OFF).manifest["settings"]
    agent = next(a for a in config["agents"] if a["name"] == "preference_inferred_a0_b0")
    output = probes.simulate_hedging_run(
        config, BONUS_OFF, [(episode, 6)], RunTask(agent, run)
    ).tables["replans"]
    (row,) = output
    assert row["false_belief"] is false and row["expert_goal"] == "blue"
    assert row["rebuild_max_abs_diff"] <= analysis_probes.REBUILT
    assert (row["position"], row["loop_horizon"], row["full_horizon"]) == (7, 6, 7)
    assert row["gap_loop"] == pytest.approx(0.028107165488876706, abs=1e-12)
    assert row["gap_full"] == pytest.approx(0.015127225827267332, abs=1e-12)
    expected = [np.nan if v is None else v for v in HEDGING_VALUES]
    got = [np.nan if v is None else v for v in json.loads(row["values_full"])]
    np.testing.assert_allclose(got, expected, atol=1e-12, equal_nan=True)


@pytest.mark.skipif(not MAIN.exists(), reason="full results folder absent")
def test_horizon_replay_equals_the_saved_scores_at_the_loop_look_ahead():
    """Step-1 states of ``preference_inferred`` in ``main`` at the 10% quantile of the blue and
    the red group, at the loop's look-ahead 6, equal the earlier offline re-score
    (``score_blue.csv``, ``score_red.csv``) and the saved root values. (Look-ahead 9 takes
    minutes per state and is not run here.)"""
    states = probes.horizon_states(MAIN, [AGENT], quantiles=(0.1,))
    found = {s["expert_goal"]: s for run in states.values() for s in run}
    assert (found["blue"]["run_id"], found["blue"]["episode"]) == (
        "preference_inferred-seed070",
        34,
    )
    assert found["blue"]["quantile_rank"] == 75 and found["blue"]["group_size"] == 748
    assert found["red"]["group_size"] == 740 and found["red"]["p_red_start"] == 1.0
    config = {
        **Results(MAIN).manifest["settings"],
        "probe": {"horizons": [6], "weights": [[0.0, 0.0], [1.0, 1.0]]},
    }
    agent = next(a for a in config["agents"] if a["name"] == AGENT)
    expected = {  # (goal, alpha): (wait, best move, destination) at look-ahead 6
        ("blue", 0.0): (0.3979303843285407, 0.3849287215391653, 4),
        ("blue", 1.0): (2.500103362176035, 2.155414013802533, 4),
        ("red", 0.0): (0.7371920557691056, 0.507584328333652, 1),
        ("red", 1.0): (2.4148422591897543, 2.3109486679006856, 1),
    }
    for goal in ("blue", "red"):
        state = found[goal]
        run = state["run_id"]
        task = RunTask(agent, int(run.rsplit("seed", 1)[1]))
        rows = probes.simulate_horizon_run(config, [state], task).tables["decisions"]
        assert len(rows) == 2
        for row in rows:
            wait, move, destination = expected[(goal, row["alpha"])]
            assert row["wait"] == pytest.approx(wait, abs=1e-9)
            assert row["best_move"] == pytest.approx(move, abs=1e-9)
            assert row["best_move_to"] == destination
        own = next(r for r in rows if r["alpha"] == 1.0)
        assert own["saved_max_abs_diff"] <= analysis_probes.REBUILT


def test_run_probe_runs_a_probe_and_writes_its_summary(trained):
    folder, summary = analysis_probes.run_probe(
        "first_action", trained, agents=[AGENT], episodes=[0, 1]
    )
    assert folder.parent.name == "probes" and summary.name == "summary.md"
    with pytest.raises(ValueError, match="needs agents"):
        analysis_probes.run_probe("hedging", trained)
    with pytest.raises(ValueError, match="unknown probe"):
        analysis_probes.run_probe("nonsense", trained, agents=[AGENT])
