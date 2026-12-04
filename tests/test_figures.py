from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from social_learning.analysis import figures, paper
from social_learning.analysis.stats import paired_contrast, seed_interval


def _rows(agents: dict[str, float], seeds: int = 6, episodes: int = 4) -> list[dict[str, Any]]:
    rng = np.random.default_rng(0)
    return [
        {
            "agent": agent,
            "seed": seed,
            "episode": episode,
            "expert_present": True,
            "log_score": level + rng.normal(0, 0.1),
            "mass_on_true_regime": 0.5 + 0.01 * episode,
        }
        for agent, level in agents.items()
        for seed in range(seeds)
        for episode in range(episodes)
    ]


def test_bands_equal_the_shared_interval_functions() -> None:
    rows = _rows({"a": 0.0, "b": -0.5})
    kept = paper.keep("present")
    level = figures.level_band(rows, "a", "log_score", kept)
    shared = seed_interval(paper.seed_means(paper.of(rows, "a", kept), "log_score"))
    assert level == (shared["mean"], shared["lower"], shared["upper"])
    gap = figures.gap_band(rows, "a", "b", "log_score", kept)
    pair = paired_contrast(
        *paper.paired_means(paper.of(rows, "a", kept), paper.of(rows, "b", kept), "log_score")
    )
    assert gap == (pair["mean"], pair["lower"], pair["upper"])


def test_window_gaps_split_by_belief() -> None:
    scored = [
        {
            "seed": s,
            "episode": e,
            "agent": m,
            "expert_log_evidence": v,
            "expert_present": True,
            "truth_false_belief": bool(e % 2),
        }
        for s in range(4)
        for e in range(40)
        for m, v in (("preference_inferred", -1.0), ("true_belief", -3.0 if e % 2 else -1.0))
    ]
    out = figures.window_gaps(scored)
    assert len(out["false belief"]) == 4
    assert all(abs(mean - 2.0) < 1e-9 for mean, _, _ in out["false belief"])
    assert all(abs(mean) < 1e-9 for mean, _, _ in out["true belief"])


def test_map_recovery_bands_use_the_fixed_step() -> None:
    scored = [
        {
            "seed": seed,
            "episode": e,
            "step": step,
            "agent": m,
            "truth_false_belief": bool(e % 2),
            "p_true_map": p if step == paper.E18_STEP else 0.99,
        }
        for seed in range(4)
        for e in range(4)
        for step in (paper.E18_STEP, 8)
        for m, p in (("preference_inferred", 0.8), ("true_belief", 0.5), ("aif_baseline", 0.4))
    ]
    bands = figures.map_recovery_bands(scored)
    assert set(bands) == set(paper.E18_FILTERS)
    assert all(abs(bands["aif_baseline"][s][0] - 0.4) < 1e-9 for s in figures.MAP_SUBSETS)


def test_social_inference_panels_save_a_pdf(tmp_path: Path) -> None:
    rows = _rows({"dynamics_equal": 0.0, "prior": -0.5, "copier": -0.2})
    windows = {
        "false belief": [(2.0, 1.5, 2.5)] * 4,
        "true belief": [(0.0, -0.1, 0.1)] * 4,
    }
    bias = {"dynamics_equal": (0.4, 0.3, 0.5), "dynamics_given": (0.0, -0.1, 0.1)}
    bands = {
        m: {"false_belief": (p, p - 0.1, p + 0.1), "true_belief": (p, p - 0.1, p + 0.1)}
        for m, p in (("preference_inferred", 0.8), ("true_belief", 0.5), ("aif_baseline", 0.4))
    }
    figure, axes = plt.subplots(2, 3)
    figures.draw_kappa_bias(axes[0, 0], bias)
    figures.draw_preference_prediction(axes[0, 1], rows)
    figures.draw_regime_mass(axes[0, 2], rows)
    figures.draw_false_belief(axes[1, 0], windows)
    figures.draw_map_recovery(axes[1, 1], bands)
    assert len([ax for ax in axes.flat if ax.has_data()]) == 5
    path = figures.save(figure, tmp_path / "fig.pdf")
    assert path.stat().st_size > 0


def test_task_utility_and_seeking_panels_save_a_pdf(tmp_path: Path) -> None:
    gaps = {"red expert": [(0.3, 0.1, 0.5)] * 2, "blue expert": [(-0.1, -0.3, 0.1)] * 2}
    weights = {"α (β = 0)": [(0.0, 0.0, 0.0), (-0.1, -0.2, 0.0), (-0.4, -0.5, -0.3)]}
    weights["β (α = 0)"] = weights["α (β = 0)"]
    figure, axes = plt.subplots(2, 2)
    by_goal = {"all experts": [(0.1, 0.0, 0.2)] * 2, **gaps}
    figures.draw_joint_gaps(
        axes[0, 0], by_goal, "Joint − independent", "gain", (0, 8, -8), figures.GOAL_STYLES
    )
    figures.draw_joint_gaps(axes[0, 1], gaps, "Joint − informed expert", "")
    figures.draw_weights(axes[1, 0], weights)
    figures.draw_beta_cost(axes[1, 1], {0.6: (np.arange(4), np.zeros((4, 3)))})
    assert len([ax for ax in axes.flat if ax.has_data()]) == 4
    assert axes[1, 0].get_title(loc="left") == "Information weights, 9 steps"
    assert len(axes[0, 0].containers) == 3  # one error-bar series per expert subset
    assert figures.save(figure, tmp_path / "fig.pdf").stat().st_size > 0
