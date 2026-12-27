# Results format

```
results/
  paper/<config>/          full runs of configs/paper/
  supplementary/<config>/  full runs of configs/supplementary/
  smoke/<config>/          smoke runs of any config
  paper.csv, paper.tex     every reported number (scripts/paper.py)
  figures/                 each as PDF and PNG (scripts/figures.py). Main: reading, finding_food,
                           gain, choosing, other_experts. Appendix: gain_all, wrong_accuracy,
                           choosing_looks, eaten_by_step, other_experts_all, robustness
```

The analysis of smoke runs writes its files under `results/smoke/`. Each config folder holds:

| File | Contents |
| --- | --- |
| `config.toml` | every setting used, with the base merged in |
| `manifest.json` | schema version (6), git commit and whether the checkout differed from it, config hash, code fingerprint, package versions, creation time, seeds merged, rows per table |
| `episodes.csv` | one row per learner, seed and episode (`choosing`: per number of glimpses) |
| `steps.csv` | one row per learner, seed, episode and step (not in `choosing`) |
| `glimpses.csv` | `choosing`: one row per watching learner, seed and glimpse |
| `evaluator.csv` | the truth, one row per seed and episode (`choosing`: per seed). No learner reads it |
| `derived/` | tables made by the analysis |

## Codes

| Thing | Values |
| --- | --- |
| Cell | 0 to 20, the open squares row by row; the start is 10 |
| Action | 0 up, 1 left, 2 stay, 3 right, 4 down, 5 eat |
| Patch | 0 red, 1 blue, 2 empty, 3 not a patch |
| Map (`contents`, `expert_cue`, `cue`) | 0 to 5, the orders of (red, blue, empty) over the patches, nearest patch first |
| `expert_wants` | 0 red, 1 blue |
| `layout` | index into the config's list of layouts |
| `offer_0` to `offer_3` | layout × 6 + map |

## Columns

**`steps.csv`**: `agent`, `seed`, `episode`, `step`, `action` (empty when watching), `cell`, `patch`,
`expert_cell` and `expert_ate` (empty when nothing of the expert was seen). With `config.toml` and
`episodes.csv` they are enough to replay the episode.

`expert_cue` is the cue of the expert and `cue` is the cue of the learner.

**`episodes.csv`** starts with `agent` and `seed`. `layout` and `cue`
follow the columns below that identify the row.

| Runs | Columns |
| --- | --- |
| foraging | `agent`, `seed`, `episode`, `layout`, `cue`, `survived` (1 if the learner found its food in time), `steps`, `checked` (it saw a patch), beliefs, `log_score` (of everything seen; empty if the learner explains nobody) |
| watching | `agent`, `seed`, `episode`, `layout`, `cue`, `moves_right` and `moves_log_score` (means over the scored actions; the log score is empty for the frequency learner), `want_right`, `true_want` |
| choosing | `agent`, `seed`, `glimpses`, `layout`, `cue`, `want_right` and `true_want` (the belief about the expert's wants when foraging begins; empty for the solitary learner), then the foraging columns from `survived` to `log_score`, on the new world |

In `choosing`, `glimpses` is 1, 2 or 3 for a learner that watches: it forages the same new world after
each number of glimpses. It is 0, with one row per seed, for the others.

The **belief** columns are `true_map`, `log_true_map`, `red_at_blue` (belief that red is where blue
is), `true_want` (in the expert's true preference), `true_cue` (in the map its cue showed) and
`cue_right` (that its cue showed the true map; for an expert without a cue this is still what the
learner believes). Each ends in `_before` (just before the first patch
check) or `_end`. A column is empty where a learner has no such belief.

**`evaluator.csv`**: `seed`, `episode` (not in `choosing`), `contents`, `expert_cue`, `expert_wants`,
`expert_horizon`, `expert_survived` (1 if the expert ate its food in time), `expert_first_patch` (0 to
2, the first patch it reached; empty if none). `expert_cue` is empty, and so is `true_cue` in the
other tables, for an expert without a cue (`smells_food`, `ignores_food`). `expert_horizon` is empty
for every kind of expert but `forager`. In `choosing` the row describes the new world.

**`glimpses.csv`**: `agent`, `seed`, `glimpse`, `offer_0` to `offer_3`, `picked` (0 to 3, which
offer), `expert_action_1` to `expert_action_3`.

## Derived tables

Each starts with `fingerprint`, the code fingerprint of the run it was made from. The analysis refuses
a table that does not match the folder's fingerprint and seeds.

| Table | Made for | Columns after `fingerprint` |
| --- | --- | --- |
| `same_records.csv` | `foraging` | `agent`, `seed`, `episode`, `checked`, the belief columns, `expert_score_before` (log probability of the expert's actions before the first check). The learners of the 2 x 2, the mind-only learner and the reaction learner on the episodes of the full learner |
| `noticeable.csv` | the foraging configs of Experiments 2 and 4 with a forager expert | `agent`, `seed`, `episode`, `log_score`, `right_log_score` (that of the learner with the true assumptions on the same records), for each explaining learner |
| `surprise.csv` | `foraging`, the configs of Experiment 4 and every config whose expert follows a rule | `agent`, `seed`, `episode`, `wants`, `moves_log_score_3`, `moves_log_score_end`, `map_bits_3`, `map_bits_end` (see below) |
| `explanations.csv` | the same configs as `surprise.csv` | `seed`, `episode`, `belief_same_as_me`, `belief_plans_3`, `belief_smells_food`, `belief_ignores_food`, `map_bits_3` (see below) |
| `situations.csv` | `choosing` | `agent`, `seed`, `glimpse`, `offer`, `picked` (0 or 1), `food_distance` (steps between the red and the blue patch), `different_directions` (1 if no first move from the start lies on a shortest path to both), `wants_information` and `cue_information` (what a glimpse of the offer is expected to tell, in nats, under the watcher's belief before it) |

**`surprise.csv`** is about a learner that stays at the start, checks no patch and watches the
expert's whole walk. `wants` is `unknown` for a learner that starts at 1/2 about what the expert
wants and `told` for one that is told it. Nothing carries over between episodes: by [Proposition
1](framework.md#the-same-moves-opposite-worlds), watching on an unknown map never tells what the
expert wants. A learner that takes the expert to want red keeps to that in both. The walk is drawn
again from the saved config and seed, and checked against `evaluator.csv`.

- `moves_log_score_3` and `moves_log_score_end`: the log probability of the first 3 moves and of all
  moves, in nats.
- `map_bits_3` and `map_bits_end`: $\log_2$ of the belief in the true map over its starting value of
  1/6, after those moves. 0 means the learner learned nothing, and below 0 that it was misled.

The learners are those of the config that explain the expert with beliefs of their own. The full
learner without look-ahead and the one without social curiosity are left out, because they believe
what the full learner believes. Beside an expert that follows a rule there is also `knows_rule`,
which knows that rule exactly (`analysis/rules.py`). It is the reference for beliefs there. Beside a
forager expert the reference is the learner with the true assumptions.

**`explanations.csv`** asks whether that learner could notice how the expert is built. It watches in
the same way, told what the expert wants, and weighs four explanations by how well each predicts the
expert's moves: a forager like itself (the full learner), one that looks 3 steps ahead, an expert that
smells its food and one that ignores food. Each gives the learner's share ε to moves it does not cover.
Belief starts at 1/4 each and, unlike in `surprise.csv`, carries over between episodes.

- `belief_<explanation>`: the belief at the end of the episode.
- `map_bits_3`: as above, for its belief about the map averaged over the four.

Beside a scripted expert none of the four is right.

## Reported numbers

`paper.csv` has one row per number: `part`, `quantity`, `group`, `estimate`, `lower`, `upper`, `runs`,
`config`. A seed is the unit: values are averaged within a seed, and the 95% interval is a bootstrap
over seeds (10,000 resamples, fixed seed). Shares and beliefs are in percent; steps, distances,
information and log scores are as saved. `paper.tex` defines `\pn{part/quantity/group/config}` and
`\pnci{...}` for the interval.

`part` is the number of the [experiment](experiments.md), or `supplementary`.

| `part` | Quantities |
| --- | --- |
| `1` | `moves_right`, `moves_log_score`, `want_right`, `true_want` |
| `2` | `survived`, `survived_first_check`, `survived_later`, `survived_after_miss`, `steps`, `eaten_by_step`, `log_score`, `noticeable` (the right learner's log score minus the learner's own), `expert_score_before`, `expert_survived`, the quantities of `surprise.csv` and `explanations.csv`, and the belief columns with `_before` and `_end` |
| `3` | `want_right`, `true_want`, `survived`, `steps`, `food_distance`, `different_directions`, `wants_information`, `cue_information` |
| `4` | `survived`, `steps`, `expert_survived`, the quantities of `surprise.csv` and `explanations.csv`; for `expert_horizon_3` also what the wrong-assumption tables of part `2` give |
| `supplementary` | `survived`, `steps`, `stayed` (the learner stayed where it was at step 1; only `learner_accuracy_70`); for `expert_scripted` also `expert_survived` and the quantities of `surprise.csv` and `explanations.csv` |

Every config whose expert has a cue also has `expert_first_cued`: the share of episodes in
which the first patch the expert reaches is where its cue puts its food.

- `survived_first_check` and `survived_later` split `survived` by whether the first patch the learner
  saw held red. They add up to `survived`.
- `survived_after_miss` is the share of episodes survived among those where the first patch did not
  hold red. It is descriptive, because learners miss on different episodes.
- `eaten_by_step` is the share of episodes in which the learner has eaten its food by that step.

`group` is a comma-separated list of labels. The quantities of `surprise.csv` use
`agent=..,expert=..,wants=unknown|told`. Those of `explanations.csv` use
`agent=weighs_explanations,episode=..`; `agent=weighs_explanations-full` is the paired
difference in `map_bits_3` from the full learner told the same.

| Label | Values |
| --- | --- |
| `agent` | a learner's name; `expert`; `a-b` (paired difference, `a` minus `b`); `interaction` ((full learner minus true-belief learner) minus (egocentric learner minus egocentric true-belief learner)) |
| `expert` | `all`, `same_food`, `other_food` (whether the expert wants red) |
| `expert_cue` | `all`, `right`, `wrong` (whether the expert's cue is right; no `right` or `wrong` rows for an expert without a cue); `wrong-right` (difference between the two) |
| `episode` | 1 to 6 |
| `episodes` | `first`, `later`, `later-first` |
| `wants` | `unknown`, `told` (whether the learner is told what the expert wants; only the quantities of `surprise.csv`) |
| `step` | 1 to 9 |
| `records` | `full` (whose episodes were replayed) |
| `true`, `assumed` | the accuracy of the expert's cue (`accuracy`) and the assumed one, in percent |
| `expert_horizon`, `assumed` | the expert's look-ahead and the assumed one, in steps |
| `prior` | the accuracy of the learner's own cue in percent, 17 or 70; `70-17` (change) |
| `glimpses` | 0, 1, 2, 3, `all` (mean over 1 to 3); `2-3` (the first learner after 2, the second after 3) |
| `glimpse` | 1, 2, 3, `all` (which glimpse an offer belonged to) |
| `offers` | `picked`, `offered` (all offers), `picked-offered` |

The `prior=17` rows of `learner_accuracy_70` come from `foraging`: their `config` is `foraging` and
their `part` is `supplementary`. The robustness configs, and the configs of Experiment 4 whose expert
has a cue, also have `expert=all,expert_cue=right` and `expert_cue=wrong` rows.

## Saving and resuming

Seeds are simulated in blocks of 50 (`seeds_per_block`). Each block is written to `parts/` under a
temporary name and then renamed. When all blocks are done they are merged into the tables, the seed
count in the manifest is updated and the parts are deleted. Rerunning the same command finishes an
interrupted run. A larger scale adds seeds to the same folder.

The code fingerprint covers `src/` without `analysis/`, the config and the packages in `uv.lock`. This
package's own version number does not count. A folder refuses a changed config or changed code. Full
runs also refuse to start while a fingerprinted file, the config or its base is uncommitted.

## Getting a run back

| Way | Needs | Gives |
| --- | --- | --- |
| Replay (`analyze.py --show`) | the tables, the config and the same code; not for `choosing`, which saves no steps | beliefs and action values at every step, by passing the saved observations through the learner again |
| Simulate again | config, git commit, `uv.lock` | the whole run; identical numbers are expected only on the same kind of machine |

In Python, `social_learning.runs.load(folder, "episodes")` returns a pandas DataFrame.
