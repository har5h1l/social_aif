"""Every number the paper reports, computed from saved results (``scripts/paper.py``).

Each experiment (E1-E11 and E18 in ``docs/experiments.md``) is a list of comparisons written as data
(``Contrast`` and ``Level``), plus a few numbers that need their own code. Every number is one
*row*: ``id``, ``experiment``, ``quantity``, ``subset``, ``window``, ``mean``, ``lower``,
``upper`` and ``runs`` (lower and upper empty for a level or a count).

Conventions, shared by every experiment:
- The run (one seed) is the unit. A level is the mean over runs of each run's mean over the
  kept episodes. A contrast takes each run's mean for the treatment and for the control over
  the same kept episodes (same config, or another config with the same root seed) and uses
  ``stats.paired_contrast``: 10,000 bootstrap draws over runs (seeds in string order, as in
  every ``analysis/`` table), seed 900001, 95% percentile interval.
- Subsets use evaluator facts that every learner of a seed shares (expert present, the expert's
  goal, its initial belief, its cue accuracy, the schedule). Treatment and control must keep the
  same episodes; a value missing in a kept episode is an error.
- Windows are episode ranges (``all``, ``0-9``, ``30-39``, ``0-19``, ``20-39``, ``3``).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from social_learning.analysis import probes
from social_learning.analysis.records import OWN_EVIDENCE, pooled_count_scores, replay
from social_learning.analysis.stats import paired_contrast, seed_interval
from social_learning.analysis.tables import Record, load_episodes, write_csv

Keep = Callable[[Record], bool]
E2_MODELS = ("preference_inferred", "true_belief", "preference_equal")
REPLAYED = (*E2_MODELS, OWN_EVIDENCE)  # E2 scores the first three, E18 all four

WINDOWS: dict[str, tuple[int, int]] = {
    "all": (0, 10**6),
    "0-9": (0, 10),
    "30-39": (30, 40),
    "0-19": (0, 20),
    "20-39": (20, 40),
    "3": (3, 4),
}
ALL = ("all",)
EARLY_LATE = ("0-9", "30-39")
THREE = ("all", "0-9", "30-39")

SUBSETS: dict[str, Keep] = {
    "all": lambda row: True,
    "present": lambda row: bool(row["expert_present"]),
    "absent": lambda row: not row["expert_present"],
    "red": lambda row: row.get("truth_expert_preference") == "red",
    "blue": lambda row: row.get("truth_expert_preference") == "blue",
    "false_belief": lambda row: bool(row.get("truth_false_belief")),
    "true_belief": lambda row: not row.get("truth_false_belief"),
    "leaves": lambda row: row.get("schedule") == "leaves",
    "not_nominal": lambda row: float(row["truth_expert_cue_accuracy"]) != 0.8,
}


def keep(subset: str, window: str = "all") -> Keep:
    """Episodes in every ``+``-joined subset (``present+blue``) and in the window."""
    low, high = WINDOWS[window]
    parts = [SUBSETS[name] for name in subset.split("+")]
    return lambda row: low <= int(row["episode"]) < high and all(part(row) for part in parts)


@dataclass
class Results:
    """Lazy per-folder loads, shared by every experiment in one call of ``numbers``."""

    root: Path
    _episodes: dict[str, list[Record]] = field(default_factory=dict)
    _replayed: dict[str, list[Record]] = field(default_factory=dict)
    opened: set[str] = field(default_factory=set)

    def folder(self, name: str) -> Path:
        """``root / name``; ``name`` is recorded in ``opened`` (the map in ``readme``)."""
        self.opened.add(name)
        return self.root / name

    def episodes(self, name: str) -> list[Record]:
        path = self.folder(name)
        if name not in self._episodes:
            self._episodes[name] = load_episodes(path)
        return self._episodes[name]

    def replayed(self, name: str) -> list[Record]:
        """Common-record scores of the three explanations and the own-evidence filter
        (``records.replay``), one row per (run, episode, step, model), each with the episode's
        ``truth_false_belief`` and ``expert_steps``."""
        self.folder(name)
        if name not in self._replayed:
            source = of(self.episodes(name), "preference_inferred")
            false_belief = {
                (row["seed"], row["episode"]): bool(row["truth_false_belief"]) for row in source
            }
            expert_steps = {
                (row["seed"], row["episode"]): int(row["expert_steps"]) for row in source
            }
            rows = replay(self.folder(name), models=REPLAYED)
            for row in rows:
                row["truth_false_belief"] = false_belief[(row["seed"], row["episode"])]
                row["expert_steps"] = expert_steps[(row["seed"], row["episode"])]
            self._replayed[name] = rows
        return self._replayed[name]


def of(rows: Iterable[Record], agent: str, kept: Keep = SUBSETS["all"]) -> list[Record]:
    return [row for row in rows if row["agent"] == agent and kept(row)]


def seed_means(rows: Iterable[Record], metric: str) -> dict[str, float]:
    """{seed: mean of metric over the rows}. Every row must carry the metric."""
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get(metric) is None:
            raise ValueError(f"{metric} missing for seed {row['seed']}, episode {row['episode']}")
        values[str(row["seed"])].append(float(row[metric]))
    return {seed: float(np.mean(v)) for seed, v in values.items()}


def paired_means(
    treatment: Sequence[Record], control: Sequence[Record], metric: str
) -> tuple[dict[str, float], dict[str, float]]:
    """Per-run means of treatment and control over the same (seed, episode) set."""
    episodes = {(row["seed"], row["episode"]) for row in treatment}
    if episodes != {(row["seed"], row["episode"]) for row in control}:
        raise ValueError("treatment and control keep different episodes")
    return seed_means(treatment, metric), seed_means(control, metric)


def contrast(
    treatment: Sequence[Record], control: Sequence[Record], metric: str
) -> dict[str, float]:
    """Treatment minus control over the same kept episodes, paired by run."""
    return paired_contrast(*paired_means(treatment, control, metric))


def level(rows: Iterable[Record], metric: str) -> dict[str, float]:
    """Mean over runs of each run's mean (no interval)."""
    means = seed_means(rows, metric)
    return {"runs": len(means), "mean": float(np.mean(list(means.values())))}


def slug(text: str) -> str:
    return text.replace(" ", "_").replace("−", "-").replace(".", "p")


def number(
    experiment: str,
    name: str,
    quantity: str,
    value: Mapping[str, float],
    *,
    subset: str = "all",
    window: str = "all",
) -> Record:
    return {
        "id": f"{experiment}.{name}",
        "experiment": experiment,
        "quantity": quantity,
        "subset": subset,
        "window": window,
        "mean": value["mean"],
        "lower": value.get("lower"),
        "upper": value.get("upper"),
        "runs": value.get("runs"),
    }


@dataclass(frozen=True)
class Contrast:
    """Treatment minus control, one row per window. ``{w}`` in ``name`` is the window."""

    name: str
    folder: str
    treatment: str
    control: str
    metric: str
    subset: str = "present"
    windows: tuple[str, ...] = ALL
    control_folder: str = ""  # another config with the same root seed; default: same folder
    quantity: str = ""


@dataclass(frozen=True)
class Level:
    """Mean over runs of one agent's metric, one row per window."""

    name: str
    folder: str
    agent: str
    metric: str
    subset: str = "present"
    windows: tuple[str, ...] = ALL
    quantity: str = ""
    interval: bool = False  # add a 95% bootstrap interval for the mean over runs


Spec = Contrast | Level


def evaluate(results: Results, experiment: str, specs: Iterable[Spec]) -> list[Record]:
    out = []
    for spec in specs:
        for window in spec.windows:
            kept = keep(spec.subset, window)
            rows = results.episodes(spec.folder)
            if isinstance(spec, Contrast):
                control = results.episodes(spec.control_folder or spec.folder)
                value = contrast(
                    of(rows, spec.treatment, kept), of(control, spec.control, kept), spec.metric
                )
                quantity = spec.quantity or f"{spec.treatment} − {spec.control}, {spec.metric}"
            else:
                kept_rows = of(rows, spec.agent, kept)
                if spec.interval:
                    means = seed_means(kept_rows, spec.metric)
                    value = paired_contrast(means, dict.fromkeys(means, 0.0))
                else:
                    value = level(kept_rows, spec.metric)
                quantity = spec.quantity or f"{spec.agent}, {spec.metric}"
            name = spec.name.format(w=slug(window))
            out.append(number(experiment, name, quantity, value, subset=spec.subset, window=window))
    return out


def pl(config: str) -> str:
    return f"preference_learning/{config}"


def wl(config: str) -> str:
    return f"world_learning/{config}"


LEARNER_A0_B0 = "preference_inferred_a0_b0"  # the world learner without information terms
LONGER, LONGER_OFF = wl("longer_episodes"), wl("longer_episodes_bonus_off")
E9_GRID = (  # the (α, β) settings of the joint learner in ``alpha_beta``
    ("0", "0"), ("0", "1"), ("0", "2"), ("1", "0"), ("2", "0"), ("1", "1"),
    ("2", "2"), ("4", "4"), ("0.5", "0.5"), ("0.5", "1.5"), ("1.5", "0.5"),
)  # fmt: skip


# ---- Part I: explaining -------------------------------------------------------------------

E1_SETTINGS = (
    "main",
    "mismatched_dynamics",
    "noisy_observation",
    "precision_overestimated",
    "precision_underestimated",
    "stochastic",
)

# fmt: off
E1: list[Spec] = [
    *(Contrast(f"{setting}.vs_{control}.{{w}}", pl(setting), "dynamics_equal", control, "log_score",
               windows=THREE if setting == "main" else ALL)
      for setting in E1_SETTINGS for control in ("prior", "copier")),
    Level("mass_true_regime.{w}", pl("main"), "dynamics_equal", "mass_on_true_regime",
          windows=EARLY_LATE),
]
# fmt: on


def e01(results: Results) -> list[Record]:
    """E1: inferring a preference. Log score per expert-present episode (nats)."""
    return evaluate(results, "e01", E1)


def e02(results: Results) -> list[Record]:
    """E2: inferring a belief that may be false (world ``main``, common records, per step)."""
    folder = wl("main")
    false_belief = {
        (row["seed"], row["episode"]): bool(row["truth_false_belief"])
        for row in of(results.episodes(folder), "preference_inferred")
    }
    by_model: dict[str, list[Record]] = defaultdict(list)
    for row in results.replayed(folder):
        by_model[row["model"]].append(row)
    for row in pooled_count_scores(results.folder(folder)):
        row["truth_false_belief"] = false_belief[(row["seed"], row["episode"])]
        by_model[row["model"]].append(row)

    for model in ("preference_inferred", "true_belief", "preference_equal", "pooled_counts"):
        for row in by_model[model]:
            row["expert_probability"] = float(np.exp(row["expert_log_evidence"]))

    def means(model: str, metric: str, kept: Keep) -> dict[str, float]:
        return seed_means((row for row in by_model[model] if kept(row)), metric)

    score = "expert_log_evidence"
    out = []
    for subset in ("all", "false_belief", "true_belief"):
        for window in THREE:
            out.append(
                number(
                    "e02",
                    f"vs_true_belief.{subset}.{slug(window)}",
                    "preference_inferred − true_belief, log score (nats per step)",
                    paired_contrast(
                        means("preference_inferred", score, keep(subset, window)),
                        means("true_belief", score, keep(subset, window)),
                    ),
                    subset=subset,
                    window=window,
                )
            )
        out.append(
            number(
                "e02",
                f"vs_pooled_counts.{subset}",
                "preference_inferred − pooled counts (other 99 runs), log score (nats per step)",
                paired_contrast(
                    means("preference_inferred", score, keep(subset)),
                    means("pooled_counts", score, keep(subset)),
                ),
                subset=subset,
            )
        )
        mass = {
            model: means(model, "mass_on_expert_belief", keep(subset))
            for model in ("preference_inferred", "preference_equal", "true_belief")
        }
        for model, values in mass.items():
            out.append(
                number(
                    "e02",
                    f"mass.{model}.{subset}",
                    f"{model}, mass on the expert's actual belief",
                    {"runs": len(values), "mean": float(np.mean(list(values.values())))},
                    subset=subset,
                )
            )
        out.append(
            number(
                "e02",
                f"mass.inferred_vs_equal.{subset}",
                "preference_inferred − preference_equal, mass on the expert's actual belief",
                paired_contrast(mass["preference_inferred"], mass["preference_equal"]),
                subset=subset,
            )
        )
    out += _probability_numbers(means)
    return out


def _probability_numbers(means: Callable[[str, str, Keep], dict[str, float]]) -> list[Record]:
    """E2 bounded score: the probability a model gave the expert's actual move, ``exp`` of the
    log score, per run over present steps (the ε-noise floor cannot dominate it)."""
    metric = "expert_probability"
    out = []
    for subset in ("false_belief", "true_belief"):
        for window in THREE:
            out.append(
                number(
                    "e02",
                    f"prob.vs_true_belief.{subset}.{slug(window)}",
                    "preference_inferred − true_belief, probability of the expert's move",
                    paired_contrast(
                        means("preference_inferred", metric, keep(subset, window)),
                        means("true_belief", metric, keep(subset, window)),
                    ),
                    subset=subset,
                    window=window,
                )
            )
        out.append(
            number(
                "e02",
                f"prob.vs_pooled_counts.{subset}",
                "preference_inferred − pooled counts (other 99 runs), probability of the "
                "expert's move",
                paired_contrast(
                    means("preference_inferred", metric, keep(subset)),
                    means("pooled_counts", metric, keep(subset)),
                ),
                subset=subset,
            )
        )
        for model in ("preference_inferred", "true_belief", "preference_equal", "pooled_counts"):
            values = means(model, metric, keep(subset))
            out.append(
                number(
                    "e02",
                    f"prob.level.{model}.{subset}",
                    f"{model}, probability of the expert's move",
                    {"runs": len(values), "mean": float(np.mean(list(values.values())))},
                    subset=subset,
                )
            )
    return out


# fmt: off
E3: list[Spec] = [
    *(Contrast(f"{setting}.{t}_vs_{c}.{{w}}", pl(setting), t, c, "log_score", windows=THREE)
      for setting, pairs in (
          ("mismatched_dynamics", (("dynamics_equal", "copier"), ("dynamics_equal", "prior"),
                                   ("dynamics_given", "dynamics_equal"))),
          ("nearest_food_expert", (("dynamics_equal", "copier"), ("dynamics_equal", "prior"))))
      for t, c in pairs),
    *(Level(f"watch_rate_late.{setting}", pl(setting), "dynamics_equal", "watched",
            windows=("30-39",), quantity="dynamics_equal, watch rate")
      for setting in ("nearest_food_expert", "main")),
]
# fmt: on


def kappa_bias(rows: Sequence[Record], agent: str) -> dict[str, float]:
    """{seed: posterior mean κ − true κ} of the agent after the last episode."""
    last = max(int(row["episode"]) for row in rows)
    return {
        str(row["seed"]): float(row["mean_kappa"]) - float(row["truth_true_kappa"])
        for row in of(rows, agent, lambda row: int(row["episode"]) == last)
    }


def e03(results: Results) -> list[Record]:
    """E3: a wrong explanation (mismatched dynamics) and a differently built expert."""
    rows = results.episodes(pl("mismatched_dynamics"))
    out = []
    for agent in ("dynamics_equal", "dynamics_given"):
        out.append(
            number(
                "e03",
                f"kappa_bias.{agent}",
                f"{agent}, posterior mean κ − true κ, last episode",
                seed_interval(kappa_bias(rows, agent)),
            )
        )
    return out + evaluate(results, "e03", E3)


# ---- Part II: watching --------------------------------------------------------------------

# fmt: off
E4_BETAS = {"0": "dynamics_equal_a1_b0", "0.5": "dynamics_equal_a1_b0p5",
            "1": "dynamics_equal_a1_b1", "2": "dynamics_equal_a1_b2", "4": "dynamics_equal_a1_b4"}
E4_ALPHAS = {"0": "dynamics_equal_a0_b1", "1": "dynamics_equal_a1_b1", "4": "dynamics_equal_a4_b1"}
E4_RATES = [
    Level(f"watch_rate.beta_{slug(beta)}", pl("alpha_beta"), agent, "watched",
          quantity=f"watch rate at β = {beta} (α = 1)")
    for beta, agent in E4_BETAS.items()
]
E4_MAIN = [Level("watch_rate_main.{w}", pl("main"), "dynamics_equal", "watched", windows=EARLY_LATE,
                 quantity="dynamics_equal (main), watch rate")]
# fmt: on


def e04(results: Results) -> list[Record]:
    """E4: watching for information (preference learning)."""
    folder = pl("alpha_beta")
    rows = results.episodes(folder)
    settings = json.loads((results.folder(folder) / "manifest.json").read_text())["settings"]
    beta_of = {str(a["name"]): float(a.get("beta", 1.0)) for a in settings["agents"]}
    cost = float(settings["learner"]["wait_cost"])
    decisions = [r for r in rows if r["expert_present"] and r.get("watch_information") is not None]
    agree = sum(
        bool(r["watched"]) == (beta_of[r["agent"]] * float(r["watch_information"]) > cost)
        for r in decisions
    )
    reference = {
        (r["seed"], r["episode"]): (r["watched"], r["utility"]) for r in of(rows, E4_ALPHAS["1"])
    }
    differ = sum(
        (r["watched"], r["utility"]) != reference[(r["seed"], r["episode"])]
        for agent in (E4_ALPHAS["0"], E4_ALPHAS["4"])
        for r in of(rows, agent)
    )
    return [
        *evaluate(results, "e04", E4_RATES),
        number("e04", "decisions", "expert-present watch decisions", {"mean": len(decisions)}),
        number("e04", "agreement", "decisions that follow β · EIG > cost", {"mean": agree}),
        number(
            "e04",
            "alpha_differences",
            "episodes where α = 0 or 4 differs from α = 1",
            {"mean": differ},
        ),
        *evaluate(results, "e04", E4_MAIN),
    ]


# fmt: off
E5_ARMS = {  # own-cue accuracy: (folder, learner, baseline, true_belief)
    "chance": (wl("main_bonus_off"), LEARNER_A0_B0, "aif_baseline_a0", "true_belief_a0_b0"),
    **{q: (wl("learner_cues"), f"preference_inferred_q{q}", f"aif_baseline_q{q}",
           f"true_belief_q{q}") for q in ("0.6", "0.8", "0.95")},
}
E5: list[Spec] = [
    spec
    for q, (folder, learner, base, tb) in E5_ARMS.items()
    for spec in (
        Level(f"baseline_utility.q{slug(q)}", folder, base, "utility", quantity="baseline utility"),
        *(spec for w in THREE for spec in (
            Contrast(f"value.q{slug(q)}.{slug(w)}", folder, learner, base, "utility", windows=(w,),
                     quantity="expert's value: preference_inferred − aif_baseline"),
            Level(f"waits.q{slug(q)}.{slug(w)}", folder, learner, "waited_first", windows=(w,),
                  quantity="step-1 wait rate"))),
        Contrast(f"true_belief_vs_baseline.q{slug(q)}", folder, tb, base, "utility"),
        Contrast(f"inferred_vs_true_belief.q{slug(q)}", folder, learner, tb, "utility"),
    )
]
# fmt: on


def e05(results: Results) -> list[Record]:
    """E5: the expert's value against the learner's own evidence (``learner_cues``)."""
    out = evaluate(results, "e05", E5)
    value = {}
    for q, (folder, learner, base, _) in E5_ARMS.items():
        rows = results.episodes(folder)
        t, c = paired_means(
            of(rows, learner, keep("present")), of(rows, base, keep("present")), "utility"
        )
        value[q] = {seed: t[seed] - c[seed] for seed in t}
    out.append(
        number(
            "e05",
            "primary",
            "expert's value at q_L = 0.95 − at chance",
            paired_contrast(value["0.95"], value["chance"]),
        )
    )
    for folder in ("main_bonus_off", "learner_cues"):
        for row in probes.first_action_contrasts(
            results.folder(wl(f"{folder}/probes/first_action"))
        ):
            if row["episodes"] != "all":
                continue
            q = "chance" if folder.startswith("main") else row["agent"].rsplit("_q", 1)[1]
            out.append(
                number(
                    "e05",
                    f"forced_move_minus_wait.q{slug(q)}",
                    "forced first action: U(move) − U(wait)",
                    {k: row[f"move_minus_wait_{k}"] for k in ("runs", "mean", "lower", "upper")},
                    subset=q,
                )
            )
    return out


# ---- Part III: using ----------------------------------------------------------------------

# fmt: off
E6: list[Spec] = [
    *(Contrast(f"main.vs_{control}.{subset}", wl("main"), "preference_inferred", control, "utility",
               f"present+{subset}")
      for control in ("true_belief", "aif_baseline", "copier")
      for subset in ("all", "false_belief", "true_belief")),
    *(Contrast(f"main.vs_{control}.{goal}.{{w}}", wl("main"), "preference_inferred", control,
               "utility", f"present+{goal}", EARLY_LATE)
      for goal in ("red", "blue", "all") for control in ("aif_baseline", "copier", "true_belief")),
    *(Contrast(f"longer.vs_true_belief.{goal}", LONGER, "preference_inferred",
               "true_belief", "utility", f"present+{goal}")
      for goal in ("all", "blue")),
    Contrast("longer_off.vs_true_belief_a1", LONGER_OFF,
             LEARNER_A0_B0, "true_belief", "utility",
             control_folder=LONGER),
    *(Level(f"level.{name}.{goal}.20-39", folder, agent, "utility", f"present+{goal}", ("20-39",))
      for name, folder, agent in (("main", wl("main"), "preference_inferred"),
                                  ("longer", LONGER, "preference_inferred"),
                                  ("longer_off", LONGER_OFF, LEARNER_A0_B0))
      for goal in ("red", "blue")),
    *(spec
      for folder, steps in (("main_bonus_off", "9"), ("longer_episodes_bonus_off", "12"))
      for control in ("true_belief_a0_b0", "aif_baseline_a0", "copier_a0")
      for spec in (
          *(Contrast(f"matched{steps}.vs_{control}.{subset}", wl(folder), LEARNER_A0_B0,
                     control, "utility", f"present+{subset}")
            for subset in ("all", "false_belief", "true_belief", "red", "blue")),
          Contrast(f"matched{steps}.vs_{control}.{{w}}", wl(folder), LEARNER_A0_B0,
                   control, "utility", windows=EARLY_LATE))),
]
# fmt: on


def e06(results: Results) -> list[Record]:
    """E6: utility with goal match and time; matched α = β = 0 controls."""
    return evaluate(results, "e06", E6)


def e07(results: Results) -> list[Record]:
    """E7: kept knowledge of the expert (retained vs reset probe on ``main``)."""
    folder = results.folder(wl("main/probes/retained"))
    out = []
    for split in ("all", "red", "blue"):
        for row in probes.retained_contrasts(folder, goal=None if split == "all" else split):
            if row["metric"] == "utility" and row["agent"] == "preference_inferred":
                out.append(
                    number(
                        "e07",
                        f"retained_vs_reset.{split}.cp{row['checkpoint']}",
                        "retained − reset, utility per evaluation episode",
                        row,
                        subset=split,
                        window=f"checkpoint {row['checkpoint']}",
                    )
                )
    return out


# fmt: off
E8: list[Spec] = [
    *(Contrast(f"{config}.{t}_vs_{c}.{subset}.{{w}}", pl(f"acquisition_{config}"), t, c,
               "task_utility", subset, ALL if subset == "absent" else THREE)
      for config, (t, c) in (("aligned", ("dynamics_equal_trust1", "dynamics_equal_trust0")),
                             ("misaligned", ("dynamics_equal_trust1", "dynamics_equal_trust0")),
                             ("mismatched", ("dynamics_given_trust1", "dynamics_equal_trust1")))
      for subset in ("all", "present", "absent")),
    *(Contrast(f"{config}.dynamics_equal_trust1_vs_copier", pl(f"acquisition_{config}"),
               "dynamics_equal_trust1", "copier", "task_utility", "all")
      for config in ("aligned", "misaligned")),
]
# fmt: on


def e08(results: Results) -> list[Record]:
    """E8: acting on an inferred preference with fixed trust τ (task utility)."""
    return evaluate(results, "e08", E8)


# ---- Part IV: information value -----------------------------------------------------------

# fmt: off
E9: list[Spec] = [
    *(Level(f"p_true_goal.a{a}_b{b}.ep3", wl("alpha_beta"), f"preference_inferred_a{a}_b{b}",
            "p_true_goal", "all", ("3",), quantity="P(expert's true goal) after episode 3")
      for a, b in (("0", "0"), ("0", "1"), ("1", "0"), ("1", "1"))),
    *(Level(f"grid.level.a{slug(a)}_b{slug(b)}", wl("alpha_beta"), f"preference_inferred_a{a}_b{b}",
            "utility", "present", ("all",), quantity=f"utility, α = {a}, β = {b}", interval=True)
      for a, b in E9_GRID),
    *(Contrast(f"grid.vs_a0_b0.a{slug(a)}_b{slug(b)}", wl("alpha_beta"),
               f"preference_inferred_a{a}_b{b}", LEARNER_A0_B0, "utility", "present", ("all",),
               quantity=f"α = {a}, β = {b} − α = β = 0, utility")
      for a, b in E9_GRID if (a, b) != ("0", "0")),
    *(Contrast(f"off_vs_on.{goal}.{{w}}", LONGER_OFF, LEARNER_A0_B0,
               "preference_inferred", "utility", f"present+{goal}", THREE,
               control_folder=LONGER, quantity="α = β = 0 − α = β = 1, utility (12 steps)")
      for goal in ("red", "blue", "all")),
    *(Contrast(f"off_vs_{control}.{goal}.{{w}}", LONGER_OFF,
               LEARNER_A0_B0, control, "utility", f"present+{goal}", THREE,
               control_folder=LONGER)
      for control, goal in (("aif_baseline", "blue"), ("true_belief", "all"))),
]
# fmt: on


def e09(results: Results) -> list[Record]:
    """E9: the information weights α and β (goal learning; 12 steps without bonuses)."""
    return evaluate(results, "e09", E9)


E10_FOLDER = wl("expert_reliability")
E10_ACCURACIES = ("0.6", "0.8", "0.95")
# fmt: off
E10_PAIRS = (("reliability_inferred_b0", "reliability_equal_b0"),
             ("reliability_inferred_b1", "reliability_equal_b1"),
             ("reliability_inferred_b0", "reliability_given_b0"),
             ("reliability_given_b0", "reliability_equal_b0"))
E10 = [Contrast(f"{t}_vs_{c}.{{w}}", E10_FOLDER, t, c, "utility", "present+not_nominal", THREE)
       for t, c in E10_PAIRS]
# fmt: on


def e10(results: Results) -> list[Record]:
    """E10: unknown expert reliability (``expert_reliability``)."""
    rows = results.episodes(E10_FOLDER)
    accuracy = {str(r["seed"]): str(float(r["truth_expert_cue_accuracy"])) for r in rows}
    utility = {(r["agent"], str(r["seed"]), int(r["episode"])): float(r["utility"]) for r in rows}
    episodes = 1 + max(int(r["episode"]) for r in rows)
    out = []
    for status in ("inferred", "equal", "given"):
        t, c = f"reliability_{status}_b1", f"reliability_{status}_b0"
        for split in ("all", *E10_ACCURACIES):
            seeds = [s for s in accuracy if split in ("all", accuracy[s])]
            for mark in (10, 20, 30, 40):
                totals = {
                    s: sum(
                        utility[(t, s, e)] - utility[(c, s, e)] for e in range(min(mark, episodes))
                    )
                    for s in seeds
                }
                out.append(
                    number(
                        "e10",
                        f"cumulative.{status}.{slug(split)}.to{mark}",
                        f"{t} − {c}, utility summed to episode {mark}",
                        seed_interval(totals),
                        subset=split,
                        window=f"to {mark}",
                    )
                )
    out += evaluate(results, "e10", E10)
    late = keep("present+not_nominal", "30-39")
    gain = {}
    for beta in ("b0", "b1"):
        inferred, equal = paired_means(
            of(rows, f"reliability_inferred_{beta}", late),
            of(rows, f"reliability_equal_{beta}", late),
            "utility",
        )
        gain[beta] = {seed: inferred[seed] - equal[seed] for seed in inferred}
    out.append(
        number(
            "e10",
            "interaction.30-39",
            "(inferred − equal at β = 1) − (inferred − equal at β = 0), episodes 30-39",
            paired_contrast(gain["b1"], gain["b0"]),
            subset="present+not_nominal",
            window="30-39",
        )
    )
    for agent in sorted({r["agent"] for r in rows if r["agent"].startswith("reliability_")}):
        for split in E10_ACCURACIES:
            mine = [
                {**r, "waits": int(r["steps"]) - int(r["moves"])}
                for r in of(rows, agent, keep("present"))
                if accuracy[str(r["seed"])] == split
            ]
            out.append(
                number(
                    "e10",
                    f"waits.{agent}.{slug(split)}",
                    f"{agent}, waits per expert-present episode",
                    level(mine, "waits"),
                    subset=split,
                )
            )
    return out


# fmt: off
E11: list[Spec] = [
    *(Contrast(f"vs_{control}.{metric}", wl("expert_leaves"), "preference_inferred", control,
               metric, "leaves")
      for control in ("aif_baseline", "copier")
      for metric in ("utility_before_leaving", "utility_after_leaving", "utility")),
    Contrast("ended_before_leaving.baseline_minus_inferred", wl("expert_leaves"), "aif_baseline",
             "preference_inferred", "ended_before_leaving", "leaves",
             quantity="aif_baseline − preference_inferred, share of episodes ended by departure"),
]
# fmt: on


def e11(results: Results) -> list[Record]:
    """E11: factual acquisition, before and after the expert leaves (``expert_leaves``)."""
    return evaluate(results, "e11", E11)


E18_FILTERS = ("preference_inferred", "true_belief", OWN_EVIDENCE)
E18_PAIRS = (
    ("preference_inferred", "true_belief"),
    ("preference_inferred", OWN_EVIDENCE),
    ("true_belief", OWN_EVIDENCE),
)


E18_STEP = 6  # the fixed scoring step: every expert-present episode of ``main`` reaches it


def e18(results: Results) -> list[Record]:
    """E18: map recovery on common records (world ``main``, replayed).

    Each filter's probability on the true map (evaluator fact, scoring only) at one step of each
    expert-present episode, per-run mean over those episodes. The primary score is at the fixed
    step ``E18_STEP``, which every expert-present episode reaches; the secondary score (ids
    ``e18.last.*``) is at the last expert-present step, ``step == expert_steps``, which only the
    episodes that lasted that long reach. ``aif_baseline`` is the own-evidence filter (never
    conditions on the expert's moves). ``e18.n_episodes.*`` count the episodes each score covers.
    """
    selectors: dict[str, tuple[str, Callable[[Record], bool]]] = {
        "": (f"at step {E18_STEP}", lambda row: row["step"] == E18_STEP),
        "last.": ("at the last expert step", lambda row: row["step"] == row["expert_steps"]),
    }
    out = []
    for prefix, (where, at_step) in selectors.items():
        scored = [
            {**row, "log_p_true_map": float(np.log(row["p_true_map"]))}
            for row in results.replayed(wl("main"))
            if at_step(row)
        ]
        by_model = {m: [row for row in scored if row["model"] == m] for m in E18_FILTERS}
        episodes = {(row["seed"], row["episode"]) for row in by_model[E18_FILTERS[0]]}
        out.append(
            number(
                "e18",
                f"n_episodes.{prefix}all",
                f"expert-present episodes scored {where}",
                {"mean": float(len(episodes))},
            )
        )
        for subset in ("all", "false_belief", "true_belief"):
            for window in THREE:
                kept = keep(subset, window)
                runs = {m: [row for row in rows if kept(row)] for m, rows in by_model.items()}
                for treatment, control in E18_PAIRS:
                    out.append(
                        number(
                            "e18",
                            f"{prefix}{treatment}_vs_{control}.{subset}.{slug(window)}",
                            f"{treatment} − {control}, log P(true map) {where}",
                            contrast(runs[treatment], runs[control], "log_p_true_map"),
                            subset=subset,
                            window=window,
                        )
                    )
                for model in E18_FILTERS:
                    out.append(
                        number(
                            "e18",
                            f"{prefix}p_true_map.{model}.{subset}.{slug(window)}",
                            f"{model}, P(true map) {where}",
                            seed_interval(seed_means(runs[model], "p_true_map")),
                            subset=subset,
                            window=window,
                        )
                    )
    return out


# fmt: off
EXPERIMENTS: dict[str, Callable[[Results], list[Record]]] = {
    "e01": e01, "e02": e02, "e03": e03, "e04": e04, "e05": e05, "e06": e06,
    "e07": e07, "e08": e08, "e09": e09, "e10": e10, "e11": e11,
    "e18": e18,
}
FOLDERS = {
    "e01": "e01_preference_inference", "e02": "e02_false_belief", "e03": "e03_wrong_explanation",
    "e04": "e04_watching", "e05": "e05_learner_cues", "e06": "e06_goal_and_time",
    "e07": "e07_kept_knowledge", "e08": "e08_adoption", "e09": "e09_information_weights",
    "e10": "e10_expert_reliability", "e11": "e11_expert_departure",
    "e18": "e18_map_recovery",
}
PRIMARY: dict[str, tuple[str, str]] = {
    "e01": ("e01.main.vs_prior.all", "dynamics_equal − prior, log score"),
    "e02": ("e02.vs_true_belief.false_belief.all",
            "preference_inferred − true_belief, log score, false-belief episodes"),
    "e03": ("e03.kappa_bias.dynamics_equal", "κ bias under equal dynamics (mismatched)"),
    "e04": ("e04.watch_rate.beta_1", "watch rate at β = 1"),
    "e05": ("e05.primary", "expert's value at q_L = 0.95 − at chance"),
    "e06": ("e06.main.vs_true_belief.all", "preference_inferred − true_belief, utility, 9 steps"),
    "e07": ("e07.retained_vs_reset.all.cp20", "retained − reset, utility, checkpoint 20"),
    "e08": ("e08.aligned.dynamics_equal_trust1_vs_dynamics_equal_trust0.present.all",
            "τ 1 − 0, task utility, aligned, expert present"),
    "e09": ("e09.off_vs_on.blue.all", "α = β = 0 − α = β = 1, utility, blue experts, 12 steps"),
    "e10": ("e10.cumulative.inferred.all.to40",
            "inferred learner, β = 1 − β = 0, utility over 40 episodes"),
    "e11": ("e11.vs_aif_baseline.utility_after_leaving",
            "preference_inferred − baseline, utility after departure"),
    "e18": ("e18.preference_inferred_vs_aif_baseline.all.all",
            "preference_inferred − own evidence, log P(true map) at step 6"),
}
# fmt: on


def numbers(results: Results, experiments: Sequence[str] = tuple(EXPERIMENTS)) -> list[Record]:
    """Number rows of the chosen experiments, each row with ``data``: the folders under
    ``results.root`` its experiment read, joined by ``;``."""
    rows = []
    for name in experiments:
        results.opened.clear()
        mine = EXPERIMENTS[name](results)
        data = ";".join(sorted(results.opened))
        rows += [{**row, "data": data} for row in mine]
    return rows


FIGURES = {
    "fig2_social_inference": ("e03", "e01", "e02", "e18"),
    "fig3_seeking": ("e05", "e09", "e10"),
    "fig4_acquisition_use": ("e06",),
}


def readme(rows: Sequence[Record]) -> str:
    """results/paper/README.md: experiment -> run sets and probes it reads -> outputs."""
    lines = [
        "# Paper results",
        "",
        "Generated by `scripts/paper.py` from the run sets in `data/`. Do not edit.",
        "",
        "A run set `data/<realization>/<config>/` comes from `configs/paper/<realization>/"
        "<config>.toml` (`scripts/run.py`); a probe `data/<realization>/<config>/probes/<probe>/` "
        "replays that run set with one change (`scripts/probe.py`).",
        "",
        "| Experiment | Numbers | Primary number | Reads (under `data/`) |",
        "| --- | --- | --- | --- |",
    ]
    data = {row["experiment"]: str(row["data"]) for row in rows}
    for experiment in EXPERIMENTS:
        if experiment not in data:
            continue
        reads = "<br>".join(f"`{name}`" for name in data[experiment].split(";"))
        numbers_file = f"`experiments/{FOLDERS[experiment]}/numbers.csv`"
        primary = PRIMARY[experiment][1]
        lines.append(f"| E{int(experiment[1:])} | {numbers_file} | {primary} | {reads} |")
    figures = ", ".join(
        f"`figures/{name}.pdf` ({', '.join(f'E{int(e[1:])}' for e in shown)})"
        for name, shown in FIGURES.items()
    )
    lines += [
        "",
        "Whole paper: `numbers.csv` (every number), `numbers.tex` (LaTeX macros `\\pn{<id>}`, "
        "`\\pnci{<id>}`), `tables/primary.tex` (Table 2), " + figures + ".",
        "",
    ]
    return "\n".join(lines)


def check(rows: Sequence[Record], reference: Sequence[Mapping[str, str]]) -> list[str]:
    """Where the number rows disagree with printed reference values.

    A reference row gives ``id`` and the printed ``mean``, ``lower``, ``upper`` as text (empty
    when not printed); a value agrees when it is within half a unit of the last printed decimal.
    Rows with a ``note`` are known, explained differences and are not checked. Reference ids of
    experiments absent from ``rows`` are skipped.
    """
    by_id = {row["id"]: row for row in rows}
    computed = {row["experiment"] for row in rows}
    problems = []
    for expected in reference:
        if expected.get("note") or expected["id"].split(".")[0] not in computed:
            continue
        row = by_id.get(expected["id"])
        if row is None:
            problems.append(f"{expected['id']}: not computed")
            continue
        for key in ("mean", "lower", "upper"):
            printed = expected[key]
            if not printed:
                continue
            decimals = len(printed.split(".")[1]) if "." in printed else 0
            if row[key] is None or abs(float(row[key]) - float(printed)) > 0.5 * 10**-decimals:
                problems.append(f"{expected['id']} {key}: {row[key]} vs printed {printed}")
    return problems


def _format(value: Any) -> str:
    """Signed, three decimals, ASCII minus (LaTeX math)."""
    return f"{float(value):+.3f}"


def numbers_tex(rows: Sequence[Record]) -> str:
    """LaTeX macros: ``\\pn{<id>}`` is the mean, ``\\pnci{<id>}`` the interval."""
    lines = [
        "% Generated by scripts/paper.py from saved results. Do not edit.",
        "\\makeatletter",
        "\\newcommand{\\pn}[1]{\\@ifundefined{pn@#1}{\\textbf{??}}{\\@nameuse{pn@#1}}}",
        "\\newcommand{\\pnci}[1]{\\@ifundefined{pnci@#1}{\\textbf{??}}{\\@nameuse{pnci@#1}}}",
    ]
    for row in rows:
        count = float(row["mean"]).is_integer() and row.get("lower") is None
        mean = f"{int(row['mean'])}" if count else _format(row["mean"])
        lines.append(f"\\@namedef{{pn@{row['id']}}}{{${mean}$}}")
        if row.get("lower") is not None:
            interval = f"[{_format(row['lower'])}, {_format(row['upper'])}]"
            lines.append(f"\\@namedef{{pnci@{row['id']}}}{{${interval}$}}")
    lines.append("\\makeatother")
    return "\n".join(lines) + "\n"


def primary_table(rows: Sequence[Record]) -> str:
    """Table 2: the primary contrast of every experiment, overall (LaTeX tabular body)."""
    by_id = {row["id"]: row for row in rows}
    lines = [
        "% Generated by scripts/paper.py. Do not edit.",
        "\\begin{tabular}{llrl}",
        "\\toprule",
        "Exp. & Primary quantity & Estimate & 95\\% interval \\\\",
        "\\midrule",
    ]
    for experiment, (key, text) in PRIMARY.items():
        if key not in by_id:
            continue
        row = by_id[key]
        ci = (
            ""
            if row.get("lower") is None
            else f"$[{_format(row['lower'])}, {_format(row['upper'])}]$"
        )
        label = f"E{int(experiment[1:])}"
        lines.append(
            f"{label} & {text.replace('_', chr(92) + '_')} & ${_format(row['mean'])}$ & {ci} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def check_reference(rows: Sequence[Record], reference: str | Path) -> list[str]:
    """``check`` against a reference CSV file."""
    with open(reference, newline="") as handle:
        return check(rows, list(csv.DictReader(handle)))


def write_paper(
    results: Results, out: str | Path, experiments: Sequence[str] = tuple(EXPERIMENTS)
) -> tuple[list[Record], list[Path]]:
    """Compute the numbers and write them under ``out``: (number rows, figure paths).

    Each experiment gets ``experiments/<eNN>_<name>/numbers.csv``. With every experiment, ``out``
    also gets ``numbers.csv``, ``README.md``, ``numbers.tex``, ``tables/primary.tex`` and the
    figures.
    """
    out = Path(out)
    rows = numbers(results, experiments)
    for experiment in experiments:
        mine = [row for row in rows if row["experiment"] == experiment]
        write_csv(out / "experiments" / FOLDERS[experiment] / "numbers.csv", mine)
    figures: list[Path] = []
    if set(experiments) == set(EXPERIMENTS):
        from social_learning.analysis.figures import draw_paper_figures  # figures imports paper

        write_csv(out / "numbers.csv", rows)
        (out / "README.md").write_text(readme(rows))
        (out / "numbers.tex").write_text(numbers_tex(rows))
        (out / "tables").mkdir(parents=True, exist_ok=True)
        (out / "tables" / "primary.tex").write_text(primary_table(rows))
        figures = list(draw_paper_figures(results, out / "figures"))
    return rows, figures
