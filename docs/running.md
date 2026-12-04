# Reproduction guide

The README covers installation, the four reproduction workflows, and the commands to
download, verify, and extract the 979 MiB archive into `results/paper/data/`.
[Fresh-clone instructions](../README.md#quick-start) · [Saved-data instructions](../README.md#rebuild-the-figures-from-saved-data)

Use `./run.sh reproduce-paper` with an empty `results/paper/data/` to run all paper
experiments and replays from scratch. Allow about 170 CPU-hours. The runner defaults to
four workers, or roughly two days on four available CPU cores. The
[results guide](results.md) describes the output files.

## Configs

Each TOML at `configs/<label>/<task>/<name>.toml` describes one experiment configuration.
The task folder matches its `realization` field. The label determines where the runs are saved.

| Label | Meaning |
| --- | --- |
| `paper` | Configurations read by `scripts/paper.py`, including supplementary analyses |
| `diagnostics` | Configurations for implementation and method checks |

`configs/tests/` holds tiny configs for the test suite only; they have no label and cannot run
at pilot or full scale. A config's sections:

| Section | Contents |
| --- | --- |
| `realization` | Task key, either `preference_learning` or `world_learning` |
| `[run]` | Episodes, steps, expert presence (`p_expert`; world learning also `p_leaves`, `leave_after`) |
| `[scale.*]` | Counts for each scale |
| `[world]` | World parameters (world learning also `social_noise`) |
| `[expert]` | Expert parameters |
| `[learner]` | Learner parameters |
| `[[agents]]` | One table per agent, with its kind and α/β (world learning also: `target`, `own_cue_accuracy`, `reliability`) |
| `[[contrasts]]` | Optional: the config's own planned contrasts (treatment, control, metric, episodes), added to the task's standard list |

**Variants.** Robustness configs vary one factor from `main.toml`. World learning's
`alpha_beta.toml` lists 11 distinct α/β settings for the joint information target, plus a
preference-only target at (1, 1). Preference learning's file lists seven settings, with
β in {0, 0.5, 1, 2, 4} at α = 1 and two negative controls, (0, 1) and (4, 1), that
must match (1, 1).
`diagnostics/preference_learning/forced_watching.toml` is the preference-learning implementation
check. [Experiments and configurations](experiments.md)
Preference-learning configs are refused if the step limit makes running out of time likely.

## Scales

- **`smoke`** (2 runs × 8 episodes, so both seeds include expert-present episodes) checks the
  pipeline. Whatever the label, it writes to `results/smoke/<task>/<config>/`.
- **`pilot`** (10 runs) and **`full`** (100 runs) write to `results/<label>/data/<task>/<config>/`;
  for example `configs/paper/world_learning/main.toml` writes to
  `results/paper/data/world_learning/main/`. A larger scale adds runs to the same folder. Both
  require substantially more compute than smoke runs.

## Scripts

```bash
uv run python scripts/run.py --config configs/paper/world_learning/main.toml --scale smoke
```

```bash
uv run python scripts/analyze.py results/smoke/world_learning/main --gifs --runs 3
```

`analyze.py` writes `<configuration output>/analysis/`; `--gifs` also renders `--runs` GIFs per agent into
`<configuration output>/gifs/`.

```bash
uv run python scripts/probe.py retained results/paper/data/world_learning/main --workers 4
```

```bash
uv run python scripts/probe.py first_action results/paper/data/world_learning/learner_cues --agents preference_inferred_q0.6 preference_inferred_q0.8 preference_inferred_q0.95 --workers 4
```

```bash
uv run python scripts/probe.py hedging results/paper/data/world_learning/longer_episodes_bonus_off --agents preference_inferred_a0_b0 --workers 2
```

```bash
uv run python scripts/probe.py horizon results/paper/data/world_learning/main --agents preference_inferred --workers 2
```

`probe.py` replays a finished world-learning configuration with one change, writes the replay
to `<configuration output>/probes/<probe>/`, then analyzes it. Supported probes are
`retained` (E7; `--checkpoints` for a short smoke lifetime), `first_action` (E5; `--episodes`
chooses the episodes, default 0–9 and 30–39), `hedging` or `horizon`. The last two plan single
decisions again; they play no new episodes. Each rebuilds the learner's belief from the saved
run, and its rebuilt values at the loop's look-ahead must equal the saved `action_values`.
`hedging` takes in-arm waits of blue-expert episodes (`--steps`, default 5 and 6; `--per-cell`
waits per step and initial belief, default 20) and plans them again with a look-ahead that covers
the rest of the episode. `horizon` takes the step-1 decision of late expert-present episodes at
quantiles of the kept belief (`--quantiles`, `--late`) and plans it at the look-aheads in
`--horizons` (default: the loop's and the whole episode) and the weight pairs in `--weights`
(for example `0,0 1,1`; default: the agent's own and `0,0`). Both need an agent that infers the
expert's goal and has no inferred cue accuracy. A whole-episode look-ahead is slow: one step-5
decision of `hedging` takes about a minute and a half, one step-1 decision of `horizon` at
look-ahead 9 takes about four minutes and 1.5 GiB.

`--workers N` runs a config's runs in N processes. Each run uses only its own named random
streams, so the tables equal those of a serial run.

To cap time and memory, wrap any command. The limit counts the whole process tree, including
descendants that start their own process group, and kills it on a breach:

```bash
uv run python tools/launch.py --minutes 60 --memory-mib 6144 -- uv run python scripts/run.py --config configs/paper/world_learning/main.toml --scale pilot --workers 4
```

## Resume

Rerun the same command. Finished runs are skipped. A results folder refuses a changed config
(rename the config or move the folder) and refuses changed code: any edit under `src/`, or to
`pyproject.toml` or `uv.lock`, changes the source fingerprint. Resume and analysis share one
receipt check: a run whose `done.json` names other source code makes both refuse. Restore that
code or start a new folder; never mix runs from different code in one folder.
