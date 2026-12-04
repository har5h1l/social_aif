# Framework

## Learning by explaining

The learner predicts what it might observe by modeling how the expert acts given its
preferences, private observations, and beliefs. The expert can have a different goal or draw
misleading private evidence. Its behavior can still inform the learner about the expert or
the environment.

The learner uses exact Bayesian conditioning over hypotheses. In world learning, a hypothesis
contains the map $x$ and the expert's unknowns $z_E$. These include parameters that persist
across episodes, such as its preference and, when inferred, cue accuracy, as well as cues
specific to the current episode. The learner reconstructs the expert's current belief and
position under each hypothesis. Only the posterior over persistent expert parameters carries
forward when a new map and new cues are drawn. In preference learning, the layout is known and
the hypothesis is the expert's preference, whose posterior carries across episodes.

## Observations and choices

- **World learning.** After each step, the joint-inference learner updates from its local observation and a
  social symbol. When present, the expert's position is visible within one edge. Beyond that
  range the symbol is `OUT_OF_VIEW`. With probability ε = 0.01 in the paper configurations,
  the channel substitutes a uniformly chosen different symbol from the nodes and
  `OUT_OF_VIEW`. `ABSENT` is exact. The learner can seek a view by moving or waiting.
- **Preference learning.** At the start of an expert-present episode, a learner can pay to wait
  one step at the hub and observe the expert's first-move symbol. Its own options are red,
  blue, and stay. Most configurations use its fixed starting preferences. In the adoption
  experiment it can act on a mixture of its starting preferences and the inferred expert
  preference, with fixed weight ω. [Task details](tasks.md#preference-learning)

Prediction is scored before the observation is used. In preference learning, scoring covers
all expert-present episodes and updating requires watching. In world learning, the common
records are scored on the social symbol at each expert-present step.
[Evaluation protocols](experiments.md#evaluation-on-common-records)

## Expected free energy

In world learning the learner maximizes expected utility (food reward minus movement cost)
plus two information terms. For the next personal and social observations $Y$, the
environmental term is $I(x;Y)$, weighted by α, and the social term is $I(z_E;Y\mid x)$,
weighted by β. Both terms are evaluated under the belief at each predicted observation
history, so the planner accounts for information already obtained along that branch.
The conditional social term assigns information shared with the map to the environmental
term. At unit weights the two terms sum to information gain about the entire hypothesis.

For `target = "joint"`, the planner computes the same information gain efficiently by
grouping hypotheses that share the map, expert preference, and reconstructed expert belief
and position, since the predicted observations depend on the hypothesis through those
quantities. The filter retains the full hypotheses. The expert's private belief alone can
discard information about its private evidence. The `"preference"` ablation restricts
the conditional social term to the expert's preference.

The world-learning expert plans with a fixed six-step look-ahead. The learner plans for the
smaller of six and the number of steps remaining. The search averages over possible future
observations and takes the best action at each future choice. Eating red ends the learner's
episode. [Code walkthrough](architecture.md#how-a-step-flows-world-learning)

In preference learning, the known layout makes the environmental term zero. Watching has
value −0.02 + max option value + β × expected information gain about the expert's preference.
The Bayesian learner favors watching when the weighted gain exceeds the cost. The adoption
experiment uses the same watching rule, and recomputes option values after an observation
using the updated posterior.

## Episodes and runs

- An **episode** uses one map or layout and ends on eating, reaching the step limit, or
  choosing to stay in preference learning.
- A **run** is one seeded sequence of episodes. Agents compared within a configuration share
  the same expert schedule for each seed. World learning includes episodes in which the expert
  leaves early.
