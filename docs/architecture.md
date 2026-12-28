# Code walkthrough

## Modules

| Module in `src/social_learning/` | Holds |
| --- | --- |
| `env.py` | The grid, maps and layouts; `World` (one episode's truth), `ForagingEnv` (`reset`, `step`), `Observation`, `View` (what the learner sees of the expert) |
| `model.py` | The generative model: `forager_model` builds A, B, C and D of a forager on a layout; its `Traits` |
| `maths.py` | Exact log-domain conditioning, `logsumexp`, entropy, softmax, the draw and the best action |
| `planning.py` | The planner: `plan`, `plan_alone`, `plan_in_view` (for a limited view), and the tabulated `action_values` |
| `agent.py` | `Agent`, the steps every agent has; `Forager`, the expert and the solitary learner, whose beliefs pymdp updates |
| `expert_model.py` | The learner's model of the expert: its `Assumptions`, `A_expert` (its policy, read as a likelihood), `B_expert` (where its action leaves it), `imagined_moves`, `glimpse_information` |
| `social.py` | `SocialLearner`, which explains the expert; and its `SocialBelief` over 72 hypotheses |
| `baselines.py` | `ReadsReactions` and `CountsColours`, which do not explain the expert's mind |
| `learners.py` | `make_learner`, which builds any learner from a config entry |
| `episodes.py` | The episodes (`walk`, `forage`, `watched`, `replay`), the experts that follow a rule, `expert_walk` (the walk of the config's kind of expert), drawing a world (`draw_world`) |
| `scores.py` | Beliefs scored against the truth, and the rows of the tables |
| `choosing.py` | The offered maps, which one is watched, the glimpses, and one seed of `choosing` |
| `loop.py` | One seed of `watching` or `foraging`, one block of seeds, `run_config` |
| `configs.py` | Reading and saving configs, and the named random streams |
| `runs.py` | Workers, and saving, merging and loading results |
| `analysis/` | See below |

| Module in `analysis/` | Holds |
| --- | --- |
| `stats.py` | One value per seed, and bootstrap intervals over seeds |
| `tables.py` | The numbers of each experiment |
| `replays.py` | Replaying saved episodes and glimpses, the derived tables, one run step by step |
| `rules.py` | A learner that knows the rule of a rule-following expert exactly (`knows_rule`), for [`surprise.csv` and `explanations.csv`](results.md#derived-tables) |
| `paper.py` | Supplementary numbers; writes every reported number |
| `figures.py` | The figures, drawn from `paper.csv` alone |

The scripts only parse arguments: `run.py` simulates, `analyze.py` prints one config's numbers or
replays one run, `paper.py` writes all numbers, and `figures.py` draws the figures
(`--root` is where `paper.csv` is; `--out` defaults to `<root>/figures/`). `tools/launch.py` caps time
and memory.

## Where A, B, C and D are used

`forager_model(layout, wants, traits)` is the only place that writes the arrays. Expert and learner
have the same ones, apart from what they want and their `Traits`. Everything else reads them:

| Reader | Reads | For |
| --- | --- | --- |
| `Forager` | A, B, D | pymdp updates the beliefs of the forager expert and the solitary learner |
| `planning.py` | A, B, C, D | where actions lead, what a patch shows, what feeds, what it is worth |
| `expert_model.py` | B, and the action values | the policy of the assumed expert, and where its actions lead |
| `SocialLearner`, `ReadsReactions` | A, D | what the learner's own cue and patch say about the map |

For the learner, the expert's action is one more observation. `A_expert[action, h]` is its likelihood
under hypothesis `h` = (what the expert wants, the map, the map its cue shows).

## What is pymdp's and what is ours

pymdp updates the beliefs of the forager expert and the solitary learner (in 64-bit). The experts that
[follow a rule](tasks.md#experts-that-follow-a-rule) are plain functions in `episodes.py`: they are
not pymdp agents, hold no beliefs and do not plan. The planner, the softmax draw and the learner's
belief about the expert are our own code. The planner is sophisticated inference. We wrote it because
pymdp has no agent that models another agent, and its planner cannot look 9 steps ahead in this task.
As in pymdp, future choices are averaged over the agent's softmax. The one difference: pymdp has no
mask, so it counts a blocked move as one more way to stay, and our planner leaves it out.

## One planner

The expert ignores the learner. So what the learner will have seen of the expert after `j` steps does
not depend on where it walks. The planner works backward over three things: the expert's actions so
far, which patches the learner will have checked, and its cell. An agent with nobody to watch is the
case with one possible sequence of expert actions. Values include the information a step is expected
to give; a learner with social curiosity also counts the information about the expert.

**Tabulated values.** The forager expert and the solitary learner watch nobody, so their action
values depend only on a few things. `action_values` computes them once per layout and set of traits.
It returns a table indexed by the wanted food, the cued map, the steps ahead, what is known about
the patches, the cell and the action. `Forager.infer_policies` looks its values up there. A learner
that explains the expert reads the same table for its model of the expert, under all 72 hypotheses
at once.

**The learner's own plans** are computed at each step with `plan`. They use what each hypothesis says
the expert will still do. A learner without look-ahead, and the reaction learner, plan as if the expert
will show nothing more.

**With a limited view** ([variants](tasks.md#variants-a-limited-view-of-the-expert)) what the
learner sees of the expert depends on where it walks or whether it watches, so the groups above are
no longer fixed by the step. The learner's belief is then a joint over hypotheses and the expert's
state (`SocialBelief.expert_states`; `expert_model.move_expert` spreads it over an unseen move).
`plan_in_view` takes every hypothesis and expert state still held, with its imagined moves and cells
(`imagined_paths`). Those with the same future are one leaf. It walks the tree of beliefs that
follow from the learner's own path; a belief is [step, the set of leaves still consistent with what
was seen, known, cell], and each is valued once. With every move seen it gives the same values as
`plan`, which the tests check.

**Imagined expert moves** are the expert's best action at each remaining step, under each hypothesis.
They are computed once for each layout, expert traits, steps left, expert cell, patches it has visited
and hypotheses under which it has eaten. Every learner and episode that reaches the same state reuses
them. How those imagined moves split the hypotheses into groups is cached as well.

## How a step flows

In foraging, the expert's whole episode is drawn first (`expert_walk`). Every learner then forages
beside the same actions (`forage`). All learners that forage have the same method names, so the loop
does not ask which one it has.

1. `q_pi, values = learner.infer_policies(belief)`: plan.
2. `action = learner.sample_action(q_pi, rng)`: draw with one uniform number.
3. `prior = learner.update_empirical_prior(action, belief)`.
4. `observation = env.step(action, expert_action)`: move; receive the own cell and patch, and the
   expert's action.
5. `belief = learner.infer_states(observation, prior)`: condition.

After the episode, `learner.learn(belief)` returns the learner for the next one.

A learner that only watches stays at the start. `watched` builds what it sees, and `replay` passes
that through it.

## How a `choosing` seed flows

`choosing.simulate_choosing_seed`:

1. Draw one new world and the expert's walk on it.
2. For a learner that `watches`, take the glimpses (`watch_maps`). The learner is told the offered
   maps. For each glimpse, it picks one of the offers: the one with the most `glimpse_information`
   (`chosen`) or any (`random`). The expert walks on that map with a new cue, and the learner sees
   its first moves.
3. The learner forages the new world once after each number of glimpses. Only what it learned about
   what the expert wants carries over.
4. A learner that does not watch forages the new world once. A learner with `preference = "given"` is
   first told what the expert wants.

All learners forage beside the same expert moves and share the stream for their own choices.

## Rules

- **Information separation.** A learner receives an `Observation`, never a `World`. The exception by
  design is `told`, above. The loop scores beliefs against the truth when it writes the tables.
- **Exact inference.** Impossible evidence raises `ImpossibleEvidence`. There is no probability floor
  (the [share for unexplained actions](framework.md#an-imperfect-explanation) is part of the model).
- **Randomness** comes only from `configs.stream_rng(root_seed, key, channel)`. All learners share the
  streams for their choices, so two learners with the same beliefs act alike.
- **Validation** happens at config, data and environment boundaries.
