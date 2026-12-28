# Configs

One TOML per experiment, with one results folder of the same name. There are 14 configs, 7 in
`paper/` and 7 in `supplementary/`, and tiny ones for the tests. [What each one tests](../docs/experiments.md).

| Folder | Holds |
| --- | --- |
| `paper/` | the four experiments |
| `supplementary/` | food worth less or more, a scripted expert, a learner with its own knowledge of the map, robustness |
| `variants/` | foraging with a limited view of the expert: `near`, `watch` and `near_watch` ([variants](../docs/tasks.md#variants-a-limited-view-of-the-expert)); not in the paper |
| `tests/` | tiny configs for the test suite, one per kind of episode and one per variant |

Full runs write to `results/<folder>/<name>/`. Smoke runs write to `results/smoke/<name>/`,
so test configs start with `tiny_`.

A name says whose setting differs from `paper/foraging`, which one, and its value:
`expert_accuracy_100` is an expert whose cue is always right, and `expert_smells_food` is the
expert of that [kind](../docs/tasks.md#experts-that-follow-a-rule).

## Base and overrides

`paper/foraging.toml` is the base of the other paper and supplementary configs. A config with
`base = "<relative path>"` states only what differs from it (one level: a base has no base). Tables
merge key by key. `learners = [names]` keeps those `[[agents]]` of the base, in that order; an own
`[[agents]]` list replaces the base's. The saved `config.toml` holds the merged result, and a full
run needs the base committed too.

## Sections

| Key or section | Contents |
| --- | --- |
| `episode` | `watching`, `foraging` or `choosing` |
| `[analysis]` | `part`, the number of the [experiment](../docs/experiments.md) (`1`, `2`, `3`, `4` or `supplementary`); `right`, the learner the others are compared with |
| `[run]` | `root_seed`, `seeds_per_block`, `steps_per_episode`, `episodes_per_run` |
| `[scale.smoke]`, `[scale.full]` | `seeds` (a multiple of `seeds_per_block`); they can override `[run]` |
| `[world]` | `step_cost` and `food`, in nats; `all_layouts` |
| `[expert]`, `[learner]` | `accuracy`, `horizon`, `precision` (γ); the expert also `kind`; the learner also `social_curiosity`, `unexplained` (ε), and `view` (`all`, the default, `near`, `watch` or `near_watch`) with `view_radius` (default 2) |
| `[choosing]` | only for `choosing`: `glimpses`, `steps_per_glimpse`, `maps_offered` |
| `[[agents]]` | `name`, `kind` (`explains`, `alone`, `reads_reactions`, `counts_colours`) |

`[expert] kind` is `forager` (the default: it plans like the learner), `scripted`, `smells_food` or
`ignores_food` (these three [follow a rule](../docs/tasks.md#experts-that-follow-a-rule)).

`right` is the learner whose assumptions are true. Beside an expert that follows a rule, no
learner's assumptions are true; there `right` is only the learner the others are compared with.

An `explains` entry states what it assumes: `preference` (`inferred`, `equal`, or `given`: told what
the expert wants), `accuracy` (how sure the expert is of its cue) and, if it is not the learner's
own look-ahead, `expert_horizon`. It can set `actual_accuracy`, how often it takes the expert's cue
to be right (without it, `accuracy`; 1/6 means the cue says nothing about the map). It can set
`foresee_expert = false`, and in `choosing` `watches` (`chosen` or
`random`; without it the learner never watches). An entry can override the learner's
`social_curiosity`: whether information about the expert counts in the value of its actions. Information
about the map always counts.

In `[learner]`, `accuracy` is how often the learner's own cue is right. 1/6 means it
knows nothing; 1 means it is told the map. A watcher in `choosing` is told the maps it is offered.
