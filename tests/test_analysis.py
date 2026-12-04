from pathlib import Path

import numpy as np
import pytest

import social_learning.loop as loop
from social_learning.analysis import stats
from social_learning.analysis.animate import render_runs
from social_learning.analysis.tables import (
    ablation_contrasts,
    agent_summary,
    contrasts,
    decomposition,
    information_by_state,
    load_episodes,
    load_steps,
    mechanism,
    write_summary,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    out = tmp_path_factory.mktemp("analysis")
    return [
        loop.run_config(ROOT / f"configs/tests/{name}.toml", scale="smoke", output_root=out)
        for name in ("preference_tiny", "world_tiny")
    ]


def test_summary_regenerates_identically_and_gifs_exist(folders):
    for folder in folders:
        first = write_summary(folder).read_text()
        assert write_summary(folder).read_text() == first
        assert "eligible pairs" in first
        assert render_runs(folder, runs=1)
        assert (folder / "analysis" / "contrasts.csv").exists()


def test_preference_episodes_carry_scores_errors_and_regime_mass(folders):
    rows = load_episodes(folders[0])
    present = [row for row in rows if row["expert_present"]]
    assert all(row["log_score"] is not None for row in present)
    assert all(row["log_score"] is None for row in rows if not row["expert_present"])
    masses = [row["mass_on_true_regime"] for row in rows if row["mass_on_true_regime"] is not None]
    assert masses and all(0 <= mass <= 1 for mass in masses)
    bayesian = [row for row in rows if row["agent"] == "dynamics_equal"]
    assert all(row["kappa_error"] >= 0 for row in bayesian)
    first = {row["run_id"]: row for row in bayesian if row["episode"] == 0}
    assert all(row["expert_observations_before"] == 0 for row in first.values())
    assert {row["treatment"] for row in contrasts(folders[0])} >= {"dynamics_equal"}
    assert agent_summary(folders[0])[0]["metric"] == "log_score"


def test_world_episodes_carry_lifetime_utility_and_social_score(folders):
    rows = load_episodes(folders[1])
    for run in {row["run_id"] for row in rows}:
        mine = [row for row in rows if row["run_id"] == run]
        assert mine[-1]["cumulative_utility"] == pytest.approx(sum(r["utility"] for r in mine))
    assert any(row["expert_log_evidence"] is not None for row in rows if row["expert_present"])
    assert all(row["expert_log_evidence"] is None for row in rows if not row["expert_present"])
    steps = {(r["agent"], r["expert"]) for r in mechanism(folders[1])}
    assert ("true_belief", "present") in steps


def test_world_contrasts_keep_absent_episodes_out_of_social_contrasts(folders):
    rows = contrasts(folders[1])
    social = [r for r in rows if r["control"] != "aif_baseline" or r["episodes"] != "absent"]
    assert all(r["episodes"] != "absent" for r in social)
    assert {r["episodes"] for r in rows} >= {"present", "present_blue", "leaves", "absent"}
    assert all(r["status"] != "complete" or r["eligible_pairs"] > 0 for r in rows)


def test_paired_contrast_requires_matching_runs():
    result = stats.paired_contrast({"0": 1.0, "1": 2.0}, {"0": 0.5, "1": 1.0})
    assert result["mean"] == pytest.approx(0.75) and result["runs"] == 2
    with pytest.raises(ValueError):
        stats.paired_contrast({"0": 1.0}, {"1": 1.0})


def test_half_finished_folder_reports_counts_and_partial(tmp_path, monkeypatch):
    real = loop.simulate_preference_run
    calls = []

    def stop_after_three(config, task):
        calls.append(task.run_id)
        if len(calls) > 3:
            raise KeyboardInterrupt
        return real(config, task)

    monkeypatch.setattr(loop, "simulate_preference_run", stop_after_three)
    with pytest.raises(KeyboardInterrupt):
        loop.run_config(
            ROOT / "configs/tests/preference_tiny.toml", scale="smoke", output_root=tmp_path
        )
    folder = tmp_path / "smoke" / "preference_learning" / "preference_tiny"
    agents = {row["agent"]: row for row in agent_summary(folder)}
    assert agents["prior"]["completed_runs"] == 1 and agents["prior"]["expected_runs"] == 2
    assert agents["prior"]["status"] == "partial"
    # Seed 0 finished for prior, copier and dynamics_equal; dynamics_given never ran.
    rows = {(r["treatment"], r["control"], r["metric"]): r for r in contrasts(folder)}
    assert rows[("dynamics_equal", "prior", "log_score")]["status"] == "partial"
    assert rows[("dynamics_equal", "prior", "log_score")]["completed_pairs"] == 1
    assert rows[("dynamics_given", "dynamics_equal", "log_score")]["status"] == "missing arm"
    text = write_summary(folder).read_text()
    assert "**Partial:** 3 of 8 runs finished" in text and "| partial |" in text


def test_subset_without_episodes_has_no_eligible_pairs(tmp_path):
    base = (ROOT / "configs/tests/world_tiny.toml").read_text()
    config = tmp_path / "no_leaves.toml"
    config.write_text(base.replace("p_leaves = 0.5", "p_leaves = 0.0"))
    folder = loop.run_config(config, scale="smoke", output_root=tmp_path)
    rows = {(r["treatment"], r["control"], r["episodes"]): r for r in contrasts(folder)}
    leaves = rows[("preference_inferred", "aif_baseline", "leaves")]
    assert leaves["completed_pairs"] == leaves["expected_pairs"] > 0
    assert leaves["eligible_pairs"] == 0 and leaves["status"] == "no eligible pairs"
    assert leaves["mean"] is None
    assert "no eligible pairs" in write_summary(folder).read_text()


def test_ablation_contrasts_appear_and_alpha_controls_match_exactly(tmp_path):
    base = (ROOT / "configs/tests/preference_tiny.toml").read_text()
    head = base[: base.index("[[agents]]")].replace("p_expert = 0.75", "p_expert = 1.0")
    agents = "".join(
        f'[[agents]]\nname = "dynamics_equal_a{a}_b{b}"\nkind = "dynamics_equal"\n'
        f"alpha = {a}.0\nbeta = {b}.0\n\n"
        for a, b in ((1, 1), (1, 0), (0, 1), (4, 1))
    )
    config = tmp_path / "ablation.toml"
    config.write_text(head + agents)
    folder = loop.run_config(config, scale="smoke", output_root=tmp_path)
    rows = {(r["treatment"], r["control"]): r for r in ablation_contrasts(folder)}
    assert ("dynamics_equal_a1_b0", "dynamics_equal_a1_b1") in rows
    assert ("dynamics_equal_a1_b1", "dynamics_equal_a1_b0") in rows
    for control in ("dynamics_equal_a0_b1", "dynamics_equal_a4_b1"):
        row = rows[(control, "dynamics_equal_a1_b1")]
        assert (row["mean"], row["lower"], row["upper"]) == (0.0, 0.0, 0.0)
        assert row["status"] == "complete"
    assert "Ablation contrasts" in write_summary(folder).read_text()


def test_target_ablation_is_compared_with_joint_reference_not_used_as_one(tmp_path):
    base = (ROOT / "configs/tests/world_tiny.toml").read_text()
    head = base[: base.index("[[agents]]")]
    agents = "".join(
        f'[[agents]]\nname = "preference_inferred_a{a}_b{b}"\nkind = "preference_inferred"\n'
        f"alpha = {a}.0\nbeta = {b}.0\n\n"
        for a, b in ((1, 1), (0, 0), (1, 0))
    )
    agents += (
        '[[agents]]\nname = "preference_inferred_a1_b1_preference_target"\n'
        'kind = "preference_inferred"\nalpha = 1.0\nbeta = 1.0\ntarget = "preference"\n'
    )
    config = tmp_path / "target.toml"
    config.write_text(head + agents)
    folder = loop.run_config(config, scale="smoke", output_root=tmp_path)
    rows = ablation_contrasts(folder)
    target = "preference_inferred_a1_b1_preference_target"
    pairs = {(r["treatment"], r["control"]) for r in rows}
    assert (target, "preference_inferred_a1_b1") in pairs
    assert all(r["control"] != target for r in rows)
    assert {r["control"] for r in rows if r["treatment"] == target} == {"preference_inferred_a1_b1"}
    assert {r["episodes"] for r in rows} == {"present", "all"}


def test_common_records_reproduce_the_source_live_score(tmp_path):
    """Replaying preference_inferred's own records through its own filter gives its live score;
    every model is scored on the same records."""
    from social_learning.analysis.records import common_record_means, replay
    from social_learning.loop import run_config
    from social_learning.runs import read_table

    root = Path(__file__).resolve().parents[1]
    folder = run_config(root / "configs/tests/world_tiny.toml", scale="smoke", output_root=tmp_path)
    rows = replay(folder)
    live = [
        float(r["expert_log_evidence"])
        for r in read_table(folder, "steps")
        if r["agent"] == "preference_inferred" and r["expert_log_evidence"] not in ("", "None")
    ]
    own = [r["expert_log_evidence"] for r in rows if r["model"] == "preference_inferred"]
    assert own == pytest.approx(live, abs=1e-9)
    models = ("preference_equal", "true_belief", "count_predictor")
    counts = {m: sum(r["model"] == m for r in rows) for m in models}
    assert counts["preference_equal"] == counts["true_belief"] == len(own)
    assert counts["count_predictor"] == len(own)
    keys = {
        m: [(r["run_id"], r["episode"], r["step"]) for r in rows if r["model"] == m] for m in models
    }
    assert sorted(keys["count_predictor"]) == sorted(keys["true_belief"])
    assert set(common_record_means(rows)) == {
        "preference_equal",
        "preference_inferred",
        "true_belief",
        "count_predictor",
    }
    masses = [r["mass_on_expert_belief"] for r in rows if r["model"] != "count_predictor"]
    assert masses and all(0.0 <= m <= 1.0 + 1e-12 for m in masses)
    believers = [r["mass_on_expert_belief"] for r in rows if r["model"] == "true_belief"]
    assert max(believers) == 0.0  # it never allows the belief a cue-driven expert holds


def test_a_config_can_declare_its_own_contrasts(tmp_path):
    text = (ROOT / "configs/tests/world_tiny.toml").read_text()
    text += (
        '\n[[contrasts]]\ntreatment = "true_belief"\ncontrol = "preference_equal"\n'
        'metric = "utility"\nepisodes = "all"\n'
    )
    path = tmp_path / "declared.toml"
    path.write_text(text)
    folder = loop.run_config(path, scale="smoke", output_root=tmp_path)
    rows = contrasts(folder)
    assert ("true_belief", "preference_equal", "utility", "all") in {
        (r["treatment"], r["control"], r["metric"], r["episodes"]) for r in rows
    }


def test_count_predictor_scores_each_symbol_before_counting_it():
    """Dirichlet-multinomial with pseudo-count 1 per symbol, context (step, previous symbol,
    learner position), counts carried across episodes, hand-computed."""
    from social_learning.analysis.records import count_scores

    def row(step, symbol, position=0):
        return {"step": step, "position": position, "expert_observation": symbol}

    alphabet = (0, 1, 2, "OUT_OF_VIEW")
    episodes = [
        [row(1, 1), row(2, "OUT_OF_VIEW")],
        [row(1, 1), row(2, "OUT_OF_VIEW"), row(3, 2)],
        [row(1, 2, position=1)],
    ]
    assert count_scores(episodes, alphabet) == pytest.approx(
        np.log([1 / 4, 1 / 4, 2 / 5, 2 / 5, 1 / 4, 1 / 4])
    )
    with pytest.raises(KeyError):
        count_scores([[row(1, 5)]], alphabet)


def test_forced_watching_gate_compares_simulation_with_the_direct_prediction(tmp_path):
    from social_learning.analysis.gate import agreement
    from social_learning.loop import run_config

    root = Path(__file__).resolve().parents[1]
    text = (root / "configs/tests/preference_tiny.toml").read_text()
    text = text.replace("p_expert = 0.75", "p_expert = 1.0")
    text = text.split("[[agents]]")[0] + (
        '[[agents]]\nname = "forced"\nkind = "dynamics_equal"\nbeta = 1.0\nwatch = "always"\n'
    )
    config = tmp_path / "forced_watching.toml"
    config.write_text(text)
    text = text.replace("[scale.smoke]\nruns = 2", "[scale.smoke]\nruns = 30")
    config.write_text(text)
    folder = run_config(config, scale="smoke", output_root=tmp_path)
    rows = agreement(folder, experts=400)
    assert [r["observations"] for r in rows] == [1]  # three episodes per smoke run
    assert rows[0]["runs"] == 30 and rows[0]["agrees"]


def test_outcome_parts_and_leaving_split_add_up_to_utility(folders):
    rows = load_episodes(folders[1])
    for row in rows:
        assert row["utility"] == pytest.approx(row["ate_red"] - 0.02 * row["moves"])
        assert row["ate_red"] + row["ate_blue"] + row["ate_nothing"] == 1
    leaves = [row for row in rows if row["schedule"] == "leaves"]
    assert leaves
    for row in leaves:
        parts = row["utility_before_leaving"] + row["utility_after_leaving"]
        assert parts == pytest.approx(row["utility"])
        if row["steps"] <= row["expert_steps"]:
            assert row["ended_before_leaving"] == 1 and row["utility_after_leaving"] == 0
    gaps = [abs(row["identity_gap"]) for row in decomposition(folders[1])]
    assert gaps and max(gaps) < 1e-12


def test_subset_eligibility_is_separate_from_run_coverage(folders):
    rows = {(r["treatment"], r["control"], r["episodes"]): r for r in contrasts(folders[1])}
    blue = rows[("preference_inferred", "preference_equal", "present_blue")]
    assert blue["completed_pairs"] == blue["expected_pairs"]
    assert blue["subset_pairs"] <= blue["completed_pairs"]
    if blue["subset_pairs"]:
        assert blue["status"] == "complete" and blue["eligible_pairs"] == blue["subset_pairs"]


def test_information_by_state_groups_steps_three_ways(folders):
    rows = information_by_state(folders[1])
    assert {row["by"] for row in rows} == {"step", "position", "visible"}
    for agent in {row["agent"] for row in rows}:
        mine = [r for r in rows if r["agent"] == agent and r["expert"] == "present"]
        totals = {by: sum(r["steps"] for r in mine if r["by"] == by) for by in ("step", "visible")}
        assert totals["step"] == totals["visible"]


def test_leaving_split_counts_each_move_and_meal_once():
    from social_learning.analysis.tables import leaving_split

    row = {"expert_steps": 2, "steps": 5, "ate": "red"}
    path = [{"step": k, "action": a, "position": a} for k, a in enumerate([1, 2, 2, 1, 4], 1)]
    # moves at steps 1, 2 (before leaving), 4 and 5 (after); red eaten at step 5 (after)
    assert leaving_split(row, path, 1.0, 0.02) == {
        "ended_before_leaving": 0.0,
        "utility_before_leaving": pytest.approx(-0.04),
        "utility_after_leaving": pytest.approx(1.0 - 0.04),
    }
    assert leaving_split({**row, "steps": 2}, path[:2], 1.0, 0.02) == {
        "ended_before_leaving": 1.0,
        "utility_before_leaving": pytest.approx(1.0 - 0.04),
        "utility_after_leaving": 0.0,
    }


def test_episodes_carry_watched_first_wait_and_true_goal_probability(folders):
    preference = load_episodes(folders[0])
    assert all(row["watched"] == float(bool(row.get("waited"))) for row in preference)
    world = load_episodes(folders[1])
    steps = {
        (row["run_id"], row["episode"]): row["action"]
        for row in load_steps(folders[1])
        if row["step"] == 1
    }
    for row in world:
        assert row["waited_first"] == float(steps[(row["run_id"], row["episode"])] == 0)
        if row.get("p_expert_red") is not None:
            red = row["truth_expert_preference"] == "red"
            expected = row["p_expert_red"] if red else 1 - row["p_expert_red"]
            assert row["p_true_goal"] == pytest.approx(expected)


def test_own_evidence_filter_never_hears_the_expert_and_scores_the_evaluator_map(folders):
    """``aif_baseline`` rows: P(true map) is a probability of the evaluator's map; replaying the
    baseline learner's own records reproduces its live map belief; and the filter on the inferred
    learner's records equals a hand filter that is told every step is expert-absent."""
    import json

    from social_learning.analysis.records import OWN_EVIDENCE, replay
    from social_learning.envs.foraging import ABSENT, MAPS
    from social_learning.loop import world_settings
    from social_learning.models import world
    from social_learning.runs import Results, read_table

    folder = folders[1]
    own = replay(folder, models=(OWN_EVIDENCE,))
    assert own and {r["model"] for r in own} == {OWN_EVIDENCE}
    assert all("expert_log_evidence" not in r for r in own)
    assert all(0.0 <= r["p_true_map"] <= 1.0 for r in own)

    settings = world_settings(Results(folder).manifest["settings"])
    maps = {
        (r["run_id"], int(r["episode"])): MAPS.index(tuple(json.loads(r["map"])))
        for r in read_table(folder, "evaluator")
        if r["agent"] == "preference_inferred" and r["map"]
    }
    steps = [r for r in load_steps(folder) if r["agent"] == "preference_inferred"]
    expected = []
    for key in sorted({(r["run_id"], int(r["episode"])) for r in steps}):
        belief = world.initialize_belief(p_red=0.5, cue_accuracy=settings.cue_accuracy)
        rows = sorted(
            (r for r in steps if (r["run_id"], int(r["episode"])) == key),
            key=lambda r: int(r["step"]),
        )
        last = max(
            int(e["expert_steps"])
            for e in load_episodes(folder)
            if (e["run_id"], int(e["episode"])) == key and e["agent"] == "preference_inferred"
        )
        for r in rows:
            belief = world.condition_observation(
                settings.graph,
                belief,
                world.Observation(str(r["local_observation"]), ABSENT),
                learner_position=int(r["position"]),
                expert_law=settings.law(),
                radius=settings.radius,
                expert_present=False,
                social_noise=settings.social_noise,
            ).belief
            if int(r["step"]) <= last:
                expected.append(float(world.map_marginal(belief)[maps[key]]))
    assert [r["p_true_map"] for r in own] == pytest.approx(expected, abs=1e-12)

    live = replay(folder, agent="aif_baseline", models=(OWN_EVIDENCE,))
    saved = {
        (r["run_id"], int(r["episode"]), int(r["step"])): r["map_marginal"]
        for r in load_steps(folder)
        if r["agent"] == "aif_baseline"
    }
    truth = {
        (r["run_id"], int(r["episode"])): MAPS.index(tuple(json.loads(r["map"])))
        for r in read_table(folder, "evaluator")
        if r["agent"] == "aif_baseline" and r["map"]
    }
    assert live
    for r in live:
        marginal = saved[(r["run_id"], r["episode"], r["step"])]
        marginal = json.loads(marginal) if isinstance(marginal, str) else marginal
        assert r["p_true_map"] == pytest.approx(
            marginal[truth[(r["run_id"], r["episode"])]], abs=1e-9
        )


def test_analyze_folder_writes_the_summary_and_optionally_gifs(folders):
    from social_learning.analysis.summary import analyze_folder

    written = analyze_folder(folders[1])
    assert folders[1] / "analysis" / "summary.md" in written
    with_gifs = analyze_folder(folders[1], gifs=True, runs=1)
    assert [p for p in with_gifs if p not in written and Path(p).suffix == ".gif"]
