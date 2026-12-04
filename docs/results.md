# Results

The generated outputs follow the configuration labels.

```
results/
  paper/
    README.md                     the map: experiment -> configurations and probes read -> outputs
                                  (written by scripts/paper.py)
    data/<task>/<config>/  runs from configs/paper/ (layout below)
    experiments/<eNN>_<name>/numbers.csv
    numbers.csv, numbers.tex, tables/primary.tex
    figures/                      fig2_social_inference.pdf, fig3_seeking.pdf,
                                  fig4_acquisition_use.pdf
  diagnostics/data/<task>/<config>/   runs from configs/diagnostics/
  smoke/<task>/<config>/              smoke runs of any config
```

Each configuration output has the following files.

```
<config>/
  config.toml        resolved config (without the scale)
  manifest.json      schema 3, config hash, source fingerprint, git commit and dirty flag, scales,
                     run list, warnings
  runs/<run_id>/     steps.csv, episodes.csv, evaluator.csv, beliefs.npz, done.json
  analysis/          summary.md, agents.csv, contrasts.csv, ablation.csv, mechanism.csv,
                     figures/*.png; world learning adds decomposition.csv (utility split
                     into P(red) and moves) and information_by_state.csv; common_records.csv
                     (world learning: each explanation scored on preference_inferred's records,
                     paired by seed); gate.csv for forced_watching (implementation check)
  gifs/              <run_id>.gif (scripts/analyze.py --gifs)
  probes/<probe>/    a replay of these runs with one change (scripts/probe.py): its own
                     config.toml, manifest.json, runs/ and analysis/ (retained.csv,
                     first_action.csv, hedging.csv or horizon.csv)
```

`<label>` is the config's folder under `configs/`, `<task>` the task key in the `realization` field
(which matches the folder below the label) and `<config>` the TOML filename without `.toml`. The run script prints the folder it used.

## Runs

A run id is `<agent>-seed<NNN>`. A run folder appears only once the run has finished, and its
`done.json` records the source fingerprint, seconds, peak memory and the git commit.

## Provenance and coverage

- **Source fingerprint.** A SHA-256 over every file under `src/` (tracked or not),
  `pyproject.toml`, `uv.lock` and the config hash, taken when the folder is created. Resuming
  with different code raises; every reader (analysis, figures, GIFs) refuses a folder whose runs
  carry different fingerprints; resume and analysis share one receipt check. The git commit is kept as information only.
- **Coverage.** `summary.md` states completed and expected runs. Every agent row shows
  `done/expected` runs. Every contrast row shows four pair counts: expected, completed (both
  arms finished), subset (both arms have episodes in the subset, e.g. blue-expert runs) and
  eligible (both also have the metric). Run coverage and subset eligibility are separate, so a
  blue-expert contrast over all finished runs is `complete` with about half the seeds. Status:
  `complete`, `partial` (runs unfinished), `missing values`, `no eligible pairs` or
  `missing arm`. Missing arms are listed, never dropped.
- **Before and after the expert leaves** (expert-leaves episodes): `utility_before_leaving` +
  `utility_after_leaving` = `utility`. Each part counts red eaten and moves made in its own
  steps; an episode that ended while the expert was present has 0 after leaving. Every leaves
  episode has both parts, so the two contrasts add up to the whole-episode contrast.
  `ended_before_leaving` reports how often an episode ended first.

## Tables

| Table | Rows | Columns (main) | Who may read it |
| --- | --- | --- | --- |
| `steps` | one per step | action, position, the learner's observations, the chosen action’s value components, including `world_information` and `expert_information` in world learning, all action values, log evidence of the joint observation and the social symbol where available, belief summary | analysis, GIFs |
| `episodes` | one per episode | expert present (in world learning, includes early expert departure; a learner with its own cues adds `own_cues` and `initial_map_marginal`; an inferred cue accuracy adds `p_expert_accuracy`), layout, option, waited, expected information gain of watching (preference learning, when the learner could watch), what it ate, steps, moves, realized utility, belief summary and regime masses | analysis |
| `evaluator` | per step (`step` set) and per episode (`step` empty) | world learning: true map, cues and expert preference (with a varied accuracy also `expert_cue_accuracy`); preference learning: true c_E, regime, expert option, per-episode expert record, `log_score`, `oracle_log_score`, expected regret, choice regret and watching cost; both: expert positions, oracle utility, regret | analysis only, never an agent input |
| `beliefs.npz` | arrays | World learning: map marginal and expert-preference belief per episode. Preference learning: full posterior at the checkpoint episodes | analysis, figures |

## Units

- **Utility** is realized: food value minus move cost (minus the wait cost in preference learning).
- **Regret** (primary, both tasks) is paired realized regret: the oracle's realized
  utility (an evaluator calculation, not an agent) on the same episode and the same slip stream, minus the learner's realized utility.
  World learning has no slips, so the oracle's utility is the shortest-path value.
- **Expected regret** (preference learning, secondary): the true value of the oracle's option minus that of the
  learner's option, plus the wait cost. It equals **choice regret** plus **watching cost**, which
  are reported separately for every agent. Option values assume running out of steps is
  negligible, which the [preference-learning configuration checks](tasks.md#preference-learning) enforce.
