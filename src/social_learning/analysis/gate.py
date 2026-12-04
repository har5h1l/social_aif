"""Simulator agreement gate for preference learning, through the live channel.

Prediction: an independent Monte Carlo of the exact grid posterior. Experts are drawn from the
prior; each observation is a record drawn from the expert's true channel (its preference,
dynamics, precision and observation noise) on a random layout, and the learner's model conditions
on it. Simulation: ``forced_watching`` runs, where every episode is expert-present and watched, so
every run has exactly k observations after k episodes (no selection by continued watching).
Both report posterior mass on the expert's true regime of the k-th layout after k observations.
Agreement: |difference| <= 3 combined standard errors.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from social_learning.analysis.tables import Record, load_episodes
from social_learning.inference import condition
from social_learning.learners import PreferenceSettings
from social_learning.loop import preference_settings
from social_learning.models import preferences as pref
from social_learning.runs import Results, stream_rng

CHECKPOINTS = (1, 5, 40)


def predicted_recovery(
    settings: PreferenceSettings,
    *,
    dynamics_given: bool = False,
    checkpoints: Sequence[int] = CHECKPOINTS,
    experts: int = 2000,
    corridor: int = 5,
    seed: int = 1,
) -> dict[int, tuple[float, float]]:
    """{k: (mean, standard error)} of the mass on the true regime after k observations."""
    rng = stream_rng(seed, "gate", "experts")
    grid, layouts = settings.grid, pref.layouts(corridor)
    model = settings.expert_model(dynamics_given=dynamics_given, models_noise=True)
    truth_channel = pref.ExpertModel(
        rho=settings.expert_rho,
        gamma=settings.expert_gamma,
        noise=settings.observation_noise,
    )
    values: dict[int, list[float]] = defaultdict(list)
    for _ in range(experts):
        truth = np.array([rng.uniform(0, 1), rng.uniform(0, grid.kappa_max)])
        log_mass = grid.uniform_prior()
        for k in range(1, max(checkpoints) + 1):
            layout = layouts[int(rng.integers(len(layouts)))]
            record = int(rng.choice(3, p=truth_channel.probabilities(truth[None], layout)[0]))
            with np.errstate(divide="ignore"):
                log_mass, _ = condition(log_mass, np.log(model.likelihood(grid, layout)[:, record]))
            if k in checkpoints:
                masses = pref.regime_masses(log_mass, grid, layout, model.rho)
                values[k].append(
                    float(masses[int(pref.regimes(truth, layout, settings.expert_rho))])
                )
    return {
        k: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))))
        for k, v in values.items()
    }


def simulated_recovery(
    folder: str | Path, agent: str, checkpoints: Sequence[int] = CHECKPOINTS
) -> dict[int, tuple[float, float, int]]:
    """{k: (mean, standard error, runs)} from watched episodes with k observations so far."""
    values: dict[int, list[float]] = defaultdict(list)
    for row in load_episodes(folder):
        k = int(row["expert_observations_before"]) + 1
        if row["agent"] == agent and row.get("waited") and k in checkpoints:
            values[k].append(float(row["mass_on_true_regime"]))
    return {
        k: (
            float(np.mean(v)),
            float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("inf"),
            len(v),
        )
        for k, v in sorted(values.items())
    }


def agreement(folder: str | Path, *, experts: int = 2000) -> list[Record]:
    """Gate rows for every forced-watching agent of a preference-learning folder."""
    settings_dict = Results(Path(folder)).manifest["settings"]
    settings = preference_settings(settings_dict)
    corridor = int(settings_dict["world"]["corridor_length"])
    rows: list[Record] = []
    for agent in settings_dict["agents"]:
        if agent.get("watch") != "always":
            continue
        predicted = predicted_recovery(
            settings,
            dynamics_given=agent["kind"] == "dynamics_given",
            experts=experts,
            corridor=corridor,
        )
        for k, (mean, se, runs) in simulated_recovery(folder, str(agent["name"])).items():
            expected, expected_se = predicted[k]
            combined = float(np.hypot(se, expected_se))
            rows.append(
                {
                    "agent": agent["name"],
                    "observations": k,
                    "runs": runs,
                    "simulated": mean,
                    "predicted": expected,
                    "difference": mean - expected,
                    "combined_se": combined,
                    "agrees": abs(mean - expected) <= 3 * combined,
                }
            )
    return rows
