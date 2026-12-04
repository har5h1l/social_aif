# Experiments

Use this page to find the configurations and comparisons behind the paper. E1–E11 and E18 are
the experiment IDs used by the analysis. E7 (retained knowledge) and E11 (expert departure)
are additional analyses in the companion. E8 (preference adjustment) is reported in the main Results section.
The manuscript groups results by attribution, behavioral prediction, environmental inference,
and task utility.

All configs share the root seed 20261116, so runs pair by seed across configs of the same
task and world. Several configurations retain a reference learner with matching settings
to verify agreement across configurations.

| Part | # | Question | Task | Configs | Primary contrast |
| --- | --- | --- | --- | --- | --- |
| I. Explaining | E1 | Can the learner infer what the expert wants? | Preference learning | `main`; robustness: `mismatched_dynamics`, `noisy_observation`, `precision_overestimated`, `precision_underestimated`, `stochastic` | `dynamics_equal` − `prior`, log score |
| | E2 | Can it infer what the expert believes, even when the belief is false? | World learning | `main` (common-record replay) | `preference_inferred` − `true_belief`, log score, false-belief episodes |
| | E3 | What happens when the explanation is wrong? | Preference learning | `mismatched_dynamics`, `nearest_food_expert` | κ error, `dynamics_equal` vs `dynamics_given` |
| II. Watching | E4 | Does it watch where the information is, and stop when it has learned? | Preference learning | `alpha_beta` | watch rate by β |
| | E5 | Does it watch when it needs the expert, and not when it does not? | World learning | `learner_cues`, `main_bonus_off`; probe `first_action` | expert's value at own-cue accuracy 0.95 vs chance; first-action move − wait beside the wait rate |
| III. Using | E6 | Does explaining improve its own choices, and when (goal match, time)? | World learning | `main`, `main_bonus_off`, `longer_episodes`, `longer_episodes_bonus_off` | `preference_inferred` − `true_belief`, utility |
| | E7 | Does knowledge of the expert pay in later episodes? | World learning | `main`; probe `retained` | retained − reset, utility |
| | E8 | Does acting on an inferred preference help its own task? | Preference learning | `acquisition_aligned`, `acquisition_misaligned`, `acquisition_mismatched` | ω = 1 − 0, task utility, aligned |
| IV. Information value | E9 | When do the information terms α and β pay, and when do they cost? | World learning | `alpha_beta`, `longer_episodes_bonus_off` vs `longer_episodes` | α = β = 0 − α = β = 1, utility, blue experts, 12 steps |
| | E10 | Does information about the expert pay when there is lasting knowledge to learn? | World learning | `expert_reliability` | inferred reliability, β = 1 − β = 0, utility over all 40 episodes |
| III. Using | E11 | Does what the learner learned from the expert's moves persist after the expert leaves? | World learning | `expert_leaves` | `preference_inferred` − `aif_baseline` and − `copier`, utility after departure |
| I. Explaining | E18 | Does explaining the expert's moves recover the map? | World learning | `main` (common-record replay) | `preference_inferred` − own evidence (`aif_baseline` filter), log P(true map) at step 6 (secondary: step 9 among episodes that reached it) |

Every config above is in `configs/paper/`. `configs/diagnostics/` holds implementation
checks: `forced_watching` (preference learning, compared with an exact calculation),
`shared_goal` and `low_cue_accuracy` (world-learning variants).

## Names in the code and in the paper

| Configuration task key (`realization`) | Paper |
| --- | --- |
| `preference_learning` | Preference learning |
| `world_learning` | World learning |

| Code (agent key) | Paper |
| --- | --- |
| `dynamics_equal` (preference learning) | learner (assumes a shared movement reliability) |
| `dynamics_given` | known reliability |
| `prior` | prior predictor |
| `copier` (preference learning) | conditional logit; copying policy in adoption |
| `preference_inferred` (world learning) | joint inference |
| `preference_equal` | fixed goal |
| `true_belief` | informed expert |
| `aif_baseline` | independent foraging; "own evidence" when replayed on common records |
| `copier` (world learning) | imitation |
| `pooled_counts` | frequency-based predictor |

## Running everything

Each config runs with `scripts/run.py` and is analyzed with `scripts/analyze.py`
([running](running.md)). Full runs are computationally expensive; measure time and memory
first with `tools/launch.py`. A probe replays completed runs with one change and writes to
`<configuration output>/probes/<probe>/`.

```bash
uv run python scripts/probe.py retained results/paper/data/world_learning/main --workers 4
```

```bash
uv run python scripts/probe.py first_action results/paper/data/world_learning/main_bonus_off --agents preference_inferred_a0_b0 --workers 4
```

```bash
uv run python scripts/probe.py first_action results/paper/data/world_learning/learner_cues --agents preference_inferred_q0.6 preference_inferred_q0.8 preference_inferred_q0.95 --workers 4
```

## Evaluation on common records

For E2, each explanation predicts the social symbol before updating on it, replaying the
joint-inference learner's records. The symbol is the observed expert position or
`OUT_OF_VIEW`, with the observation channel applied. The generative models score its log
probability given the preceding record and the current personal observation. The bounded
score (`e02.prob.*`) averages the corresponding probabilities over expert-present steps
within each run. A symbol explained only by channel noise costs many nats on the log scale.
The bounded score shows how these observations affect mean predicted probability.

E18 (`e18.*`) evaluates three updates on the same records: joint inference, the
informed-expert model, and the own-evidence filter (`aif_baseline`). All three receive the
joint-inference learner's personal observations. The first two also receive its social
symbols. The true map is used by the evaluator to score log P(true map). The primary score
uses the posterior after step 6, which every expert-present episode of `main` reaches.
The learner first reaches a patch at step 7 on these records, so through step 6 the
own-evidence filter remains at its uniform map prior. The secondary score (`e18.last.*`)
uses the posterior after step 9, the scheduled final step of `main`. Episodes that end
before step 9 are excluded for all three filters. Step 9 was the original evaluation point.
The manuscript reports step 6 as primary because it isolates social evidence.
`e18.n_episodes.all` and `e18.n_episodes.last.all` count the episodes each score covers. A
per-run mean over the scored episodes gives paired contrasts `preference_inferred` −
`true_belief`, `preference_inferred` − own evidence and `true_belief` − own evidence, for all,
false-belief and true-belief episodes in windows all, `0-9` and `30-39`, plus each filter's mean
P(true map) with its interval.

E9 also gives the eleven (α, β) settings of the joint learner in `alpha_beta` (9-step expert-present episodes, all expert goals): `e09.grid.level.a<α>_b<β>` is the mean utility
with its interval, and `e09.grid.vs_a0_b0.a<α>_b<β>` the paired contrast against α = β = 0.
A decimal point in a slug is written `p` (`a0p5_b1p5`).

The E2 belief check comes with `scripts/analyze.py results/paper/data/world_learning/main`
(`analysis/common_records.csv`; per-row values from `analysis.records.replay`).

## Rebuilding the paper results

One command recomputes every number the paper quotes from the saved runs and probes in
`results/paper/data/`.

```bash
uv run python scripts/paper.py
```

The output goes to `results/paper/`: one folder per experiment (`experiments/e01_preference_inference/`
… `e11_expert_departure/`, `e18_map_recovery/`), each with a `numbers.csv`, plus `README.md` (the map of experiments to
the configurations and probes each reads, recorded as they are read), `numbers.csv`, `numbers.tex`,
`tables/primary.tex` and `figures/fig2_social_inference.pdf`, `fig3_seeking.pdf`,
`fig4_acquisition_use.pdf` for all experiments together (the manuscript’s Figs. 4, 6 and 5, respectively; manuscript Figs. 1–3 are LaTeX diagrams).
Fig. 4 shows E3, E1, E2, E18; Fig. 5 shows E6; Fig. 6 shows E5, E9, E10. Figure bands use the
same per-run means and bootstrap as the numbers. `--experiments e05 e10` rebuilds only those
experiments (it writes only their folders). Each row has an id (`e05.value.q0p95.all`), the
quantity, the subset, the episode window, the number of runs, the mean and, for contrasts, a
95% interval. `numbers.tex` defines `\pn{id}` (the mean) and `\pnci{id}` (the interval), so
the manuscript never holds a hand-typed number. The shared E2/E18 replay takes about 2.5 minutes (the common-record
replay and the frequency-based predictor, shared with Fig. 4); the other experiments take seconds
each.

Conventions (`analysis/paper.py`); each experiment there is a list of comparisons written as
data (`Contrast`, `Level`) plus a few numbers with their own code:

- **The run is the unit.** A rate or level is the mean within each run, then the mean over
  runs. A contrast takes each run's mean for both learners over the same kept episodes (a
  mismatch, or a missing value, is an error) and uses `stats.paired_contrast`: 10,000 bootstrap
  draws over runs, seeds in string order ("0", "1", "10", …) as in every `analysis/` table,
  seed 900001.
- **Windows** are episodes `0-9`, `30-39`, `0-19`, `20-39` or all episodes. **Subsets** are
  expert-present episodes, the expert's goal (red or blue), false or true initial expert belief,
  the expert's cue accuracy and the schedule; each is an evaluator fact all learners of a seed
  share.
- **Check against the receipts.** `tests/references/paper_numbers.csv` holds the
  three-decimal numerical reference values. `./run.sh paper` compares the generated results
  with those values. The test suite also checks them when saved results are available. Rows with a note differ for a stated
  reason: the receipt pooled episodes instead of averaging runs (E4 watch rates, E6 levels), or
  it bootstrapped outside `stats.paired_contrast` with another seed order or random seed (means
  agree; interval endpoints move by at most 0.007).

Configuration outputs read, under `results/paper/data/` (the generated `results/paper/README.md` is the
authoritative list):

| # | Run sets read |
| --- | --- |
| E1 | `preference_learning/main` and the five robustness configs |
| E2 | `world_learning/main` (replayed) |
| E3 | `preference_learning/mismatched_dynamics`, `nearest_food_expert`, `main` |
| E4 | `preference_learning/alpha_beta`, `main` |
| E5 | `world_learning/learner_cues`, `main_bonus_off`, and their `probes/first_action` |
| E6 | `world_learning/main`, `main_bonus_off`, `longer_episodes`, `longer_episodes_bonus_off` |
| E7 | `world_learning/main/probes/retained` |
| E8 | `preference_learning/acquisition_aligned`, `_misaligned`, `_mismatched` |
| E9 | `world_learning/alpha_beta`, `longer_episodes`, `longer_episodes_bonus_off` |
| E10 | `world_learning/expert_reliability` |
| E11 | `world_learning/expert_leaves` |
| E18 | `world_learning/main` (replayed) |

## Cross-configuration references

| Configuration | Reference learner | Matching reference |
| --- | --- | --- |
| `main_bonus_off` | `preference_inferred_a0_b0` | `alpha_beta`'s `preference_inferred_a0_b0` |
| `learner_cues` | `aif_baseline_a0` (no own cues) | `main_bonus_off`'s `aif_baseline_a0` |
| `expert_reliability` | `reliability_equal_b0`, `_b1` on seeds with accuracy 0.8; `aif_baseline_a0` on every seed | `alpha_beta`'s `preference_inferred_a0_b0`, `_a0_b1`; `main_bonus_off`'s `aif_baseline_a0` |
