# Experiments

The paper has one [task](tasks.md) and four experiments. Each uses one or more configs from
[`configs/`](../configs/README.md).

| Experiment | Question | Map | Configs |
| --- | --- | --- | --- |
| 1. Understanding someone | What does the expert want, even when it is mistaken? | known | `watching` |
| 2. Learning about the world through them (main) | Does explaining the expert help the learner find its own food, and how much of that comes from linking the expert's mind to the world? | unknown | `foraging`; `expert_accuracy_100` |
| 3. Choosing where to watch | Where would the learner watch the expert, and does it help it find food later? | known while watching, then unknown | `choosing` |
| 4. When they are built differently | The shared structure is wrong. When does explaining still help? | unknown | `expert_smells_food`, `expert_ignores_food`, `expert_horizon_3`; also `expert_scripted`, not in the paper |

An assumption about the expert can be wrong in two ways. In Experiments 1 and 2 the shortcut
learners have the **contents** of the explanation wrong: what the expert wants, or how accurate its
cue is. In Experiment 4 the **structure** is wrong: the expert does not work as the learner assumes.

The measure of finding food is the share of episodes in which the learner
[finds its food in time](tasks.md#the-world). The code calls this `survived`.

In a config, and in `paper.csv`, `part` is the number of the experiment: `1`, `2`, `3`, `4` or
`supplementary`.

## Configs

There are 14 configs. The usual expert is a forager whose cue is right 70% of the time and that looks
9 steps ahead. The learners are named as in the paper, with their code names under
[Learners](#learners).

| Config in `paper/` | `part` | Expert | Learners |
| --- | --- | --- | --- |
| `watching` | 1 | usual | full learner, true-belief learner, frequency learner |
| `foraging` | 2 | usual | full learner, mind-only learner, true-belief learner, egocentric learner, solitary learner, egocentric true-belief learner, reaction learner, full learner without look-ahead, full learner without social curiosity |
| `expert_accuracy_100` | 2 | cue always right | *assumes 70%*, *assumes 100%* |
| `choosing` | 3 | usual | full learner (chosen situation), full learner (random situation), full learner (no observation), learner given the preference, solitary learner |
| `expert_smells_food` | 4 | [smells its food](tasks.md#experts-that-follow-a-rule) | full learner, true-belief learner, egocentric learner, full learner without look-ahead, solitary learner |
| `expert_ignores_food` | 4 | [ignores food](tasks.md#experts-that-follow-a-rule) | the same five |
| `expert_horizon_3` | 4 | looks 3 steps ahead | full learner, full learner told the look-ahead, true-belief learner, egocentric learner, full learner without look-ahead |

The solitary learner never sees the expert, so `expert_accuracy_100` and `expert_horizon_3` take it
from `foraging`.

| Config in `supplementary/` | Question | Setting | Learners |
| --- | --- | --- | --- |
| `expert_scripted` | What if the expert follows a simple script? | [scripted](tasks.md#experts-that-follow-a-rule), cue right 70% of the time | the four base learners |
| `food_2`, `food_8` | What if food is worth less or more? | food worth 2 or 8 nats, for both agents | the four base learners and the mind-only learner |
| `all_layouts` | Robustness | all 72 layouts | the same five |
| `steps_8` | Robustness | 8 steps and 8-step look-ahead | the same five |
| `unexplained_5pct` | Robustness | ε = 0.05 | the same five |
| `learner_accuracy_70` | Does the expert still help a learner with its own knowledge of the map? | the learner's [own cue](tasks.md#the-learners-own-starting-belief) is right 70% of the time | full learner, solitary learner |

The **four base learners** are the full learner, the true-belief learner, the egocentric learner and
the solitary learner.

## Main text and appendix

| Experiment | Main text | Appendix | Not in the paper |
| --- | --- | --- | --- |
| 1 | full learner, true-belief learner, frequency learner, split by whether the expert's cue is right | none | none |
| 2 | full learner, mind-only learner, true-belief learner, egocentric learner, solitary learner; one sentence each on `expert_accuracy_100`, the full learner without social curiosity, the reaction learner and the full learner without look-ahead | `food_2`, `food_8`, `all_layouts`, `steps_8` and `unexplained_5pct`, in one figure | egocentric true-belief learner; `learner_accuracy_70` |
| 3 | one look: full learner (chosen situation, random situation, no observation); solitary learner; learner given the preference as the ceiling | none | two and three looks |
| 4 | `expert_smells_food`, `expert_ignores_food`, `expert_horizon_3`: for each, the full learner, its reference and the solitary learner | none | true-belief learner, egocentric learner and full learner without look-ahead beside each of the three; `expert_scripted` |

The **reference** of Experiment 4 says what full knowledge of an expert would give. For beliefs beside
an expert that follows a rule, it is a learner that knows the rule exactly
([`knows_rule`](results.md#derived-tables), in the analysis only). It never forages, so there is no
reference for finding food beside such an expert. Beside the expert that looks 3 steps ahead, the
reference is the learner told that look-ahead, for beliefs and for finding food.

## Comparisons

**1. Understanding someone.** All learners watch the same episode, so a difference in prediction
comes from the explanation. The outcomes are the expert's next action and what it wants. The full
learner is compared with the true-belief learner, split by whether the expert's cue is right. The
frequency learner is the simple baseline.

**2. Learning about the world through them.** The learner forages for 6 episodes beside an expert it
has not met.

- The full learner against the solitary learner, for experts that want the same food as the learner
  and the other food.
- The full learner against the mind-only learner. Both
  [explain the expert's mind alike](framework.md#the-same-moves-the-same-mind-different-worlds) until
  the expert reaches a patch or the learner checks one, if they start with the same belief about what
  it wants. Only the full learner lets the cue say something about the map.
- A 2 x 2 of what is inferred and what is assumed: the full learner, the true-belief learner, the
  egocentric learner and the egocentric true-belief learner.
- The reaction learner is a rival that does not explain the expert. The full learner without
  look-ahead is its fair match.
- The full learner without social curiosity against the full learner shows what the social term does
  when the expert is always in view.
- Outcomes: finding food in time, steps, and beliefs about the expert and the map. They are also
  split by whether the expert's cue is right. How often the expert finds its own food is a reference.
- A **same-records** analysis replays the episodes of the full learner through the other belief
  updates, so that all learners have the same evidence.
- **A wrong accuracy:** the true accuracy (70 or 100%) against the assumed one. The 70% row comes
  from `foraging`, where the full learner is *assumes 70%* and the true-belief learner is *assumes
  100%*. The measures are the cost against the right explanation, the harm against the solitary
  learner, and how much better the right explanation predicts what the learner saw.

**3. Choosing where to watch.** The learner takes one, two or three
[looks](tasks.md#choosing-where-to-watch) in known situations. Then it forages for one episode beside
the same expert on a new map.

- The full learner after looks it chose against the full learner after random looks. One look is the
  main result.
- The outcomes are being right about what the expert wants, and finding food in the new episode.
- The full learner without any look and the solitary learner show what happens without watching. The
  learner given the preference shows what
  knowing the expert's wants is worth.

**4. When they are built differently.** The learner forages as in Experiment 2, beside an expert that
its explanation does not describe.

| Expert | What the learner gets wrong |
| --- | --- |
| Smells its food | It takes the expert to have had a cue. It never did |
| Ignores food | It reads wants and a cue into moves that have neither |
| Looks 3 steps ahead | The full learner takes it to plan 9 steps ahead |
| Scripted (not in the paper) | It takes the expert to plan and to weigh what it may learn |

For each expert the analysis reports four things:

- how surprised the learner is: the log probability of the expert's moves;
- what watching teaches it about the map: its belief in the true map, in bits;
- whether it finds its food in time;
- whether it could notice how the expert is built: a learner that weighs four explanations by how well
  they predict the moves, and its belief in the right one after 1, 2 and 6 episodes.

The first two come from [`surprise.csv`](results.md#derived-tables), for a learner that only watches.
The figure shows them after 3 moves, for a learner that is told what the expert wants: on an unknown
map, watching alone never tells it. The third is for the learner that forages and has to work out
what the expert wants. For the expert that looks 3 steps
ahead, the analysis also reports the cost of the wrong look-ahead, as for a wrong accuracy. The last
comes from [`explanations.csv`](results.md#derived-tables). That learner only watches, and beside the
scripted expert none of its four explanations is right.

## Learners

The docs use the names of the paper. This table maps them to the code.

| Paper | Code (`name`) | What it assumes or does |
| --- | --- | --- |
| full learner | `full` | works out what the expert wants and which cue it got; fixed assumptions are those true of the usual expert |
| full learner told the look-ahead | `told_look_ahead` (`expert_horizon_3`) | the full learner, told that the expert looks 3 steps ahead |
| true-belief learner | `true_belief` | the expert's cue is always right, and the expert is sure of it |
| egocentric learner | `egocentric` | the expert wants red |
| egocentric true-belief learner | `egocentric_true_belief` | both of the two above |
| mind-only learner | `mind_only` | the full learner, except that the cue says nothing about the map (`actual_accuracy` = 1/6); it still takes the expert to be 70% sure of its cue (`accuracy` = 0.7) |
| *assumes 70% / 100%* | `assumes_70`, `assumes_100` | the expert's cue has that accuracy |
| full learner without look-ahead | `no_look_ahead` | beliefs of the full learner; plans as if the expert will show nothing more |
| full learner without social curiosity | `no_social_curiosity` | the full learner without the social term |
| reaction learner | `reaction` | learns from where the expert eats or leaves |
| frequency learner | `frequency` | the expert wants the colour it has eaten most |
| solitary learner | `solitary` | has no expert |
| full learner (chosen situation) (`choosing`) | `curious` | picks the most socially informative situation |
| full learner (random situation) (`choosing`) | `random_pick` | is given a situation at random |
| full learner (no observation) (`choosing`) | `never_watched` | forages without watching first |
| learner given the preference (`choosing`) | `told_wants` | is told what the expert wants; no watching |

The exact rules are in [the task](tasks.md#rules-that-change-numbers).

## Settings and pairing

| Setting | Value |
| --- | --- |
| Episode length and look-ahead | 9 steps |
| Food; step cost | 4 nats; 0.08 nats |
| Choice precision γ, expert and learner | 25 |
| Social curiosity, learner only | on (off in the learner without social curiosity) |
| Accuracy of the expert's cue | 70% |
| Share for unexplained actions, ε | 0.01 |
| Episodes | 1 in `watching`, 6 when foraging, 1 after the looks in `choosing` |
| Looks in `choosing` | 1 to 3; each is 1 of 4 situations and 3 actions watched |
| Seeds | 50 at smoke scale, 5,000 at full |

A config changes a setting only as its row under [Configs](#configs) says. These settings were chosen
with exploratory simulations. Full runs use root seed 0 and seeds 0, 1, 2 and so on, so
learners and configs are paired by seed. Smoke runs use root seed 1. A seed is the unit of every
interval.
