import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from social_learning.analysis import paper
from social_learning.analysis.records import START, count_context, pooled_count_scores
from social_learning.analysis.stats import paired_contrast
from social_learning.analysis.tables import load_episodes, load_steps
from social_learning.envs.foraging import OUT_OF_VIEW

ROOT = Path(__file__).resolve().parents[1]


def episode(agent, seed, number, value, **facts):
    return {"agent": agent, "seed": seed, "episode": number, "utility": value, **facts}


def test_contrast_pairs_runs_over_the_same_kept_episodes():
    treatment = [episode("t", 0, 0, 1.0), episode("t", 0, 1, 3.0), episode("t", 1, 0, 2.0)]
    control = [episode("c", 0, 0, 0.5), episode("c", 0, 1, 1.5), episode("c", 1, 0, 1.0)]
    result = paper.contrast(treatment, control, "utility")
    assert result == paired_contrast({"0": 2.0, "1": 2.0}, {"0": 1.0, "1": 1.0})
    assert result["mean"] == pytest.approx(1.0)


def test_contrast_refuses_unmatched_episodes_and_missing_values():
    treatment = [episode("t", 0, 0, 1.0), episode("t", 0, 1, 2.0)]
    with pytest.raises(ValueError, match="different episodes"):
        paper.contrast(treatment, [episode("c", 0, 0, 0.0)], "utility")
    with pytest.raises(ValueError, match="utility missing"):
        paper.contrast(treatment, [episode("c", 0, 0, 0.0), episode("c", 0, 1, None)], "utility")


def test_keep_joins_subsets_and_a_window():
    rows = [
        episode("a", 0, n, 0.0, expert_present=n % 2 == 0, truth_expert_preference="red")
        for n in range(40)
    ]
    assert sum(paper.keep("all", "0-9")(r) for r in rows) == 10
    assert sum(paper.keep("present+red", "30-39")(r) for r in rows) == 5
    assert not any(paper.keep("present+blue")(r) for r in rows)


def test_specs_name_one_row_per_window(tmp_path):
    rows = [
        episode(agent, seed, n, float(agent == "t") + seed, expert_present=True)
        for agent in ("t", "c")
        for seed in range(3)
        for n in range(40)
    ]
    results = paper.Results(tmp_path, {"f": rows})
    out = paper.evaluate(
        results,
        "e99",
        [
            paper.Contrast("x.{w}", "f", "t", "c", "utility", windows=paper.THREE),
            paper.Level("y", "f", "t", "utility"),
        ],
    )
    assert [row["id"] for row in out] == ["e99.x.all", "e99.x.0-9", "e99.x.30-39", "e99.y"]
    assert out[0]["mean"] == pytest.approx(1.0) and out[0]["lower"] == pytest.approx(1.0)
    assert out[3]["mean"] == pytest.approx(2.0) and out[3]["lower"] is None


def test_numbers_tex_defines_a_mean_and_an_interval_macro_per_row():
    rows = [
        paper.number(
            "e99", "x", "a contrast", {"runs": 3, "mean": -0.1234, "lower": -0.2, "upper": 0.05}
        ),
        paper.number("e99", "n", "a count", {"mean": 12}),
    ]
    text = paper.numbers_tex(rows)
    assert "\\@namedef{pn@e99.x}{$-0.123$}" in text
    assert "\\@namedef{pnci@e99.x}{$[-0.200, +0.050]$}" in text
    assert "\\@namedef{pn@e99.n}{$12$}" in text
    assert "pnci@e99.n" not in text


def test_pooled_counts_score_each_run_from_the_other_runs_only_at_weight_zero(tmp_path):
    from social_learning.loop import run_config, world_settings
    from social_learning.runs import Results

    folder = run_config(ROOT / "configs/tests/world_tiny.toml", scale="smoke", output_root=tmp_path)
    settings = world_settings(Results(folder).manifest["settings"])
    alphabet = (*range(settings.graph.nodes), OUT_OF_VIEW)
    present_for = {
        (r["run_id"], r["episode"]): int(r["expert_steps"])
        for r in load_episodes(folder)
        if r["agent"] == "preference_inferred"
    }
    by_episode = defaultdict(list)
    for r in load_steps(folder):
        if (
            r["agent"] == "preference_inferred"
            and int(r["step"]) <= present_for[(r["run_id"], r["episode"])]
        ):
            by_episode[(r["run_id"], r["episode"])].append(r)
    records = defaultdict(list)  # run -> [(context, symbol)] in order
    for (run, _), rows in sorted(by_episode.items()):
        previous = START
        for r in sorted(rows, key=lambda x: int(x["step"])):
            symbol = r["expert_observation"]
            symbol = int(symbol) if isinstance(symbol, (int, float)) else symbol
            records[run].append((count_context(r, previous), symbol))
            previous = symbol
    expected = []
    for run, items in records.items():
        others = [item for other, rows in records.items() if other != run for item in rows]
        for context, symbol in items:
            same = [s for c, s in others if c == context]
            expected.append(np.log((same.count(symbol) + 1) / (len(same) + len(alphabet))))
    scores = [r["expert_log_evidence"] for r in pooled_count_scores(folder, weight=0.0)]
    assert len(records) >= 2
    assert scores == pytest.approx(expected)


def test_primary_table_escapes_learner_names_for_latex():
    row = paper.number(
        "e06", "main.vs_true_belief.all", "q", {"mean": 0.1, "lower": 0.0, "upper": 0.2}
    )
    table = paper.primary_table([{**row, "id": paper.PRIMARY["e06"][0]}])
    line = next(line for line in table.splitlines() if line.startswith("E6 &"))
    assert "preference\\_inferred" in line and "preference_inferred" not in line


def test_check_flags_values_that_do_not_round_to_the_printed_ones():
    rows = [paper.number("e99", "x", "q", {"mean": 0.1234, "lower": 0.05, "upper": 0.2})]
    reference = [
        {"id": "e99.x", "mean": "0.123", "lower": "0.051", "upper": "", "note": ""},
        {"id": "e99.y", "mean": "1.000", "lower": "", "upper": "", "note": ""},
        {"id": "e99.z", "mean": "9.000", "lower": "", "upper": "", "note": "known"},
        {"id": "e98.w", "mean": "9.000", "lower": "", "upper": "", "note": ""},
    ]
    assert paper.check(rows, reference) == [
        "e99.x lower: 0.05 vs printed 0.051",
        "e99.y: not computed",
    ]


@pytest.mark.slow
@pytest.mark.skipif(
    not (ROOT / "results/paper/data/world_learning/expert_leaves").exists(),
    reason="needs saved full results",
)
def test_paper_numbers_agree_with_the_receipts():
    """Every number the receipts printed (tests/references/paper_numbers.csv) is recomputed from
    saved results, except E2 (a 2.5-minute replay; `scripts/paper.py --check` covers it)."""
    with open(ROOT / "tests/references/paper_numbers.csv", newline="") as handle:
        reference = list(csv.DictReader(handle))
    experiments = [name for name in paper.EXPERIMENTS if name != "e02"]
    assert (
        paper.check(
            paper.numbers(paper.Results(ROOT / "results/paper/data"), experiments), reference
        )
        == []
    )


def _replayed_rows(p_fixed, p_last):
    """Replay rows for 3 runs x 40 episodes (8 expert steps); even episodes hold a false belief.

    The probability on the true map is ``p_fixed`` at step 6, ``p_last`` at the last expert step
    (8) and 0.99 elsewhere. Every tenth episode ends at step 7, so it has no step 8.
    """
    rows = []
    for model in p_fixed:
        for seed in range(3):
            for number in range(40):
                for step in range(1, 7 if number % 10 == 9 else 9):
                    p = {6: p_fixed[model], 8: p_last[model]}.get(step, 0.99)
                    rows.append(
                        {
                            "seed": seed,
                            "episode": number,
                            "step": step,
                            "model": model,
                            "expert_steps": 8,
                            "truth_false_belief": number % 2 == 0,
                            "p_true_map": p + 0.01 * seed if p < 0.99 else p,
                        }
                    )
    return rows


def test_e18_scores_the_map_at_a_fixed_step_and_at_the_last_expert_step(tmp_path):
    fixed = {
        "preference_inferred": 0.8,
        "true_belief": 0.5,
        "preference_equal": 0.1,
        "aif_baseline": 0.4,
    }
    last = {
        "preference_inferred": 0.7,
        "true_belief": 0.3,
        "preference_equal": 0.1,
        "aif_baseline": 0.2,
    }
    results = paper.Results(tmp_path, {}, {paper.wl("main"): _replayed_rows(fixed, last)})
    out = {row["id"]: row for row in paper.e18(results)}
    row = out["e18.preference_inferred_vs_aif_baseline.false_belief.all"]
    assert row["runs"] == 3 and row["lower"] is not None
    assert row["mean"] == pytest.approx(
        np.mean([np.log(0.8 + 0.01 * s) - np.log(0.4 + 0.01 * s) for s in range(3)])
    )
    level = out["e18.p_true_map.true_belief.all.0-9"]
    assert level["mean"] == pytest.approx(0.51) and level["lower"] is not None
    secondary = out["e18.last.p_true_map.true_belief.all.0-9"]
    assert secondary["mean"] == pytest.approx(0.31)  # step 8 only; 0.99 elsewhere is unused
    assert out["e18.n_episodes.all"]["mean"] == 120
    assert out["e18.n_episodes.last.all"]["mean"] == 108  # episodes that ended at step 7 drop out
    assert "e18.p_true_map.preference_equal.all.all" not in out  # E18 compares three filters
    pairs = {
        ("preference_inferred", "true_belief"),
        ("preference_inferred", "aif_baseline"),
        ("true_belief", "aif_baseline"),
    }
    for treatment, control in pairs:
        for subset in ("all", "false_belief", "true_belief"):
            for window in ("all", "0-9", "30-39"):
                for prefix in ("", "last."):
                    assert f"e18.{prefix}{treatment}_vs_{control}.{subset}.{window}" in out
    assert "e18" in paper.EXPERIMENTS and paper.FOLDERS["e18"] and paper.PRIMARY["e18"][0] in out


def test_e02_probability_numbers_are_exp_of_the_log_score_per_run(tmp_path):
    scores = {
        "preference_inferred": -0.1,
        "true_belief": -1.0,
        "preference_equal": -2.0,
        "pooled_counts": -0.5,
    }
    rows = defaultdict(list)
    for model, score in scores.items():
        for seed in range(3):
            for number in range(40):
                rows[model].append(
                    {
                        "seed": seed,
                        "episode": number,
                        "truth_false_belief": number % 2 == 0,
                        "expert_probability": float(np.exp(score)) + 0.01 * seed,
                    }
                )
    out = {
        row["id"]: row
        for row in paper._probability_numbers(
            lambda model, metric, kept: paper.seed_means(
                (r for r in rows[model] if kept(r)), metric
            )
        )
    }
    row = out["e02.prob.vs_true_belief.false_belief.all"]
    assert row["runs"] == 3 and row["mean"] == pytest.approx(np.exp(-0.1) - np.exp(-1.0))
    assert out["e02.prob.vs_pooled_counts.true_belief"]["mean"] == pytest.approx(
        np.exp(-0.1) - np.exp(-0.5)
    )
    assert out["e02.prob.level.true_belief.false_belief"]["mean"] == pytest.approx(
        np.exp(-1.0) + 0.01
    )


def test_write_paper_writes_each_experiment_and_the_whole_paper_files(tmp_path, monkeypatch):
    import social_learning.analysis.figures as figures

    def e99(results):
        return [
            paper.number("e99", "x", "q", {"mean": 0.1234, "lower": 0.05, "upper": 0.2}),
        ]

    monkeypatch.setattr(paper, "EXPERIMENTS", {"e99": e99})
    monkeypatch.setattr(paper, "FOLDERS", {"e99": "e99_fake"})
    monkeypatch.setattr(paper, "PRIMARY", {"e99": ("e99.x", "fake")})
    monkeypatch.setattr(figures, "draw_paper_figures", lambda results, out: [out / "fig.pdf"])
    out = tmp_path / "paper"
    rows, drawn = paper.write_paper(paper.Results(tmp_path), out, ["e99"])
    assert [row["id"] for row in rows] == ["e99.x"] and drawn == [out / "figures" / "fig.pdf"]
    for name in ("numbers.csv", "README.md", "numbers.tex", "tables/primary.tex"):
        assert (out / name).exists()
    assert (out / "experiments" / "e99_fake" / "numbers.csv").read_text().count("\n") == 2
    reference = tmp_path / "reference.csv"
    reference.write_text("id,mean,lower,upper,note\ne99.x,0.123,0.051,,\n")
    assert paper.check_reference(rows, reference) == ["e99.x lower: 0.05 vs printed 0.051"]
    partial = tmp_path / "partial"
    monkeypatch.setattr(paper, "EXPERIMENTS", {"e99": e99, "e98": e99})
    rows, drawn = paper.write_paper(paper.Results(tmp_path), partial, ["e99"])
    assert drawn == [] and not (partial / "numbers.csv").exists()


@pytest.mark.skipif(
    not (ROOT / "results/paper/data/world_learning/alpha_beta").exists(),
    reason="needs saved full results",
)
def test_e09_grid_has_a_level_for_each_setting_and_a_contrast_against_zero():
    out = {row["id"]: row for row in paper.e09(paper.Results(ROOT / "results/paper/data"))}
    slugs = [f"a{paper.slug(a)}_b{paper.slug(b)}" for a, b in paper.E9_GRID]
    assert len(slugs) == len(set(slugs)) == 11
    for name in slugs:
        assert out[f"e09.grid.level.{name}"]["lower"] is not None
        assert (f"e09.grid.vs_a0_b0.{name}" in out) == (name != "a0_b0")
    assert out["e09.grid.vs_a0_b0.a2_b0"]["mean"] < 0 < out["e09.grid.level.a0_b0"]["mean"]
