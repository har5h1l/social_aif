# Architecture

## Modules

| Module | Responsibility |
| --- | --- |
| `agent.py` | `Agent`: native pymdp agent with persistent knowledge of the expert's preference; option-level model for preference learning |
| `inference.py` | Exact log-domain Bayes over hypotheses; `ImpossibleEvidence` |
| `control.py` | Action selection with random ties from the tie stream; expected information gain |
| `maths.py` | logsumexp, entropy, prospective information decomposition |
| `envs/foraging.py` | `Graph` (hub with arms of any length), `ForagingWorld` (positions, slips, eating), map/cue draws, observations |
| `models/world.py` | World learning: hypotheses, the expert's private belief, joint conditioning |
| `models/preferences.py` | Preference learning: grid, option values, regimes, the expert observation model, EIG of watching |
| `planning/si.py` | Planners for the world-learning expert and learner (merge uninformative social symbols) |
| `planning/search.py` | Project-owned sophisticated-inference search; future choices take the best action (max); a precision gives pymdp's softmax version |
| `learners.py` | Every agent kind for both tasks, behind one per-episode interface; tie draws are keyed per episode |
| `loop.py` | Episodes and runs for both tasks; `run_config`; `results_folder` (smoke runs to `results/smoke/`, others to `results/<label>/data/`) |
| `probes.py` | Replays of a finished world-learning configuration with one change, written inside it at `probes/<probe>/`: retained versus reset (E7), forced first action (E5), hedging and horizon (re-planning single decisions) |
| `runs.py` | Config loading (the label comes from the config's folder), results folders, per-run atomic writes, resume, named random streams |
| `analysis/` | `tables` (metrics, contrasts, summary), `records` (common-record prediction, expert-belief check, map recovery), `probes` (analysis, and `run_probe` for `probe.py`), `summary` (`analyze_folder`, for `analyze.py`), `stats`, `paper` (every number the paper quotes, per experiment; `write_paper`, `check_reference`), `figures` (the paper's Figs. 4–6), `animate` (GIFs, `analyze.py --gifs`), `gate` (implementation verification) |

## How a step flows (world learning)

1. **Decide.** `loop.world_episode` calls `learner.decide(step)`. The planner,
   `planning.si.plan_learner`, uses the memoized expert decision model to forecast the expert
   under each supported hypothesis, then searches over possible observations and actions in
   `planning.search`. The learner breaks ties using the run’s tie stream.
2. **Move.** `ForagingWorld.step_learner` and `step_expert` move both agents. The real expert acts
   on its private belief through the same decision model.
3. **Observe and update.** The learner observes its local label and the noisy social symbol.
   `WorldBeliefLearner.observe` calls `models.world.condition_observation`.
   `preference_inferred` and `true_belief` carry the expert-preference posterior across
   episodes. When the learner infers cue accuracy, it also carries the conditional
   distribution of accuracy given preference.
4. **Record.** Rows go to `steps` and `evaluator`. Truth never enters a learner call.

## Rules

- **Validation** happens only at boundaries: config load, saved-data load, environment input. The
  one exception is genuine scientific failure (impossible evidence, float32 support loss,
  incomplete native trees).
- **Caches** live on immutable objects or behind pure functions. The expert's decision model, for example, is
  memoized by the expert’s private state.
- **Randomness** comes only from named streams `stream_rng(root_seed, key, channel)`.
