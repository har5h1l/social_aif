# The task

There is one foraging world. The [experiments](experiments.md) change what the learner knows, what
the expert is like and what the learner assumes. The names of learners in *italics* are
[defined there](experiments.md#learners). The [framework](framework.md) describes inference
and the objective.

## The world

A learner and an expert start in the centre of a 5x5 grid with four blocked cells.

```
. . . . .
. # . # .
. . S . .
. # . # .
. . . . .
```

- **Patches.** Each episode has three: one red, one blue, one empty. Both agents know where they
  are. A *map* says which patch holds what, so there are six maps.
- **Layouts.** Patches lie 2, 3 and 4 steps from the start and at least 2 steps apart (72 layouts).
  Episodes draw from the 48 where walking to all three takes at least 9 steps, so no agent can
  check every patch and still eat. With all layouts switched on, all 72 are used.
- **Actions.** Up, left, stay, right, down and eat. Only open moves are possible, and eating only on
  a patch. Vision has no errors: an agent sees what a patch holds when it arrives.
- **Eating.** Eating the food it wants ends an agent's foraging. Eating anything else does nothing
  and uses the step.
- **Time.** Each episode has 9 steps. The measure is whether the learner **finds its food in
  time**, that is, eats it within the episode. The code calls this surviving (`survived`). An agent
  knows how many steps it has left. Planning looks 9 steps ahead, or as far as the steps that remain.
- **Preferences.** To both agents the wanted food is worth 4 nats, and every step costs 0.08 nats,
  including waiting (unless a config says otherwise). These are part of how an agent chooses, not of
  the measure.

## The expert

- The usual expert is a forager like the learner: same planner, food and step values and eating
  rule. It wants red or blue, each with probability 1/2, drawn once per run.
- It does not see the map. At the start of each episode it receives a **cue**: one observation of the
  map through its A matrix. The cue is one of the six maps. It is the true map with a set
  probability, its **accuracy** A (70% unless a config says otherwise), and each of the other five
  maps is equally likely. The expert knows how accurate cues are, so it starts 70% sure of the cued
  map and 6% sure of each other one. Seeing a patch on arrival is always right. The learner never
  sees the expert's cue.
- It ignores the learner. It never teaches, hides or reacts. After eating its food it stays put.

The learner has its own taste: it always wants red.

## Experts that follow a rule

A config can replace the forager with an expert that follows a fixed rule (`[expert] kind`; the
default is `forager`). These experts hold no beliefs, do not plan and are not pymdp agents. Each
still wants red or blue, except that `ignores_food` never acts on it. They ignore the learner.

**Moving.** All three walk by one habit: they take the first of up, left, right and down that lies on
a shortest path to their goal. Distances are counted in steps through open cells. The **nearest**
patch is the one the fewest steps from the expert's cell. Ties go to the patch that is nearer to the
start, which is the order in which the layout lists its patches.

| `kind` | Cue | Rule |
| --- | --- | --- |
| `scripted` | yes | It goes to the patch where its cue puts its food, while that patch can still hold it, given every patch it has seen. Otherwise it goes to the nearest patch that can. It eats on a patch that holds its food, and only there. |
| `smells_food` | none | It smells a patch from at most 2 steps away. At every cell, from the start on: if its food is within reach, it goes there. Otherwise it rules out for good every patch within reach, and goes to the nearest patch it has not ruled out. On reaching its food it eats. |
| `ignores_food` | none | It draws a random open cell and walks to it. Each time it arrives, it draws a random other open cell. It never eats. |

After eating, `scripted` and `smells_food` stay where they are. `ignores_food` moves at every step.

## Episodes and runs

A **run** is one seed, with one expert. In `watching` and `foraging` it is a sequence of episodes. The
layout, map and the expert's cue are redrawn each episode. The expert's preference stays. A
learner carries over only what it believes about that preference (the reaction learner carries over its
own belief, see below). An expert without a cue has none to redraw.

All random draws come from named streams that depend on the seed and episode, never on a learner or
a config setting. Learners within a config face the same worlds and the same expert actions. Configs
with the same root seed share maps, and share layouts when they use the same set of layouts.

At the start of a run the learner gives each preference 1/2, unless it takes the expert's preference
to be its own or is told it. It gives each map 1/6, except where it is told the map (`watching`, and
the watching in `choosing`) and in `learner_accuracy_70`.

## Kinds of episode

| `episode` | What happens |
| --- | --- |
| `watching` | The learner knows the map and watches the expert's whole episode. It does not move. |
| `foraging` | The learner does not know the map. It forages beside the expert. |
| `choosing` | The learner picks where to watch the expert, then forages beside it on a new map. |

## Rules that change numbers

### Order within a step

The learner chooses, then both agents act, then the learner sees the expert's action and its own
patch. When the learner eats its food, the episode ends and it sees nothing more of the expert.

### Equal best actions

The planner imagines the usual expert taking its best action. When several actions tie (within $10^{-10}$),
it takes the first in a fixed order: up, left, stay, right, down, eat. This is the order of the cells
the moves lead to, with eating last.

### What the learner's planner knows

Every hypothesis stays in the plan unless evidence has ruled it out. There is no pruning of unlikely
hypotheses. The preference carries over as plain log probabilities, with no chance of a new expert.

### Reaction learner

The reaction learner does not model what the expert believes or plans. It assumes the expert eats one
colour, red or blue (1/2 each at first), except for slips. The slip rate is 1, 5, 10 or 20%, equally
likely at first. A slip means eating another or an empty patch, or leaving the liked one.

- A **visit** starts when the expert arrives at a patch and ends when it leaves.
- The evidence is "ate" at the first eat of the visit, or "left without eating" on leaving. Later
  eats in that visit add nothing.
- A visit still open without eating when the episode ends gives no evidence.
- The learner never uses whether the expert already has what it wants.

It keeps one exact belief over map, colour and slip rate (6 x 2 x 4 = 48), so a patch it checks later
also changes what earlier visits meant. Colour and slip rate carry over between episodes. It plans as
if the expert will show it nothing more.

### Without look-ahead

This learner has the beliefs of the full learner. Its planner gets only the current belief about the
map and no future expert actions.

### Without social curiosity

This learner infers like the full learner. Its planner leaves out the
[social term](framework.md#objective).

### Frequency learner

The frequency learner only watches. It takes the expert to want the colour it has seen it eat most,
and carries the counts between episodes. It predicts a shortest path to that colour, and eating once
there. When the two colours are level, it guesses one of them. Nothing is drawn: the score is the
average over the two guesses.

### Predicting the next action

- The prediction is the most probable action before the expert acts, with staying and eating
  included.
- If $n$ actions tie for most probable (within $10^{-9}$), the action scores $1/n$ when it is one of
  them, and 0 otherwise.
- Actions are scored until the expert has eaten its food, then averaged within the episode. Analysis
  averages over episodes.
- The frequency learner gives some actions probability 0, so it has no log score.

### Preference right

The learner is right when the more probable preference is the true one. A tie (within $10^{-12}$)
scores 1/2.

### Before the first patch check

In foraging episodes, the belief "before" is the one held just before the learner first sees a patch.
The step that shows the patch also shows an expert action. "Before" excludes both. An episode without
a check is scored at its end.

### The learner's own starting belief

The learner receives a cue of its own before each episode, drawn independently of the expert's. It
is the true map with the learner's own accuracy, and each other map is equally likely. The learner
starts with exactly those probabilities. In code this is one observation through an A matrix; D stays
uniform. The full learner and the solitary learner receive the same cue.

At an accuracy of 1/6 the cue says nothing (foraging, in every config but
`learner_accuracy_70`).
At 1 the cue is the true map (`watching`, and the watching in `choosing`).

### Choosing where to watch

A **situation** is a layout with known contents. One look (`glimpse` in code) is the expert's first 3
actions in one situation.

**Watching.**

- For each of looks 1, 2 and 3, the learner is offered 4 different situations. They are drawn evenly
  from the 48 layouts and 6 maps, anew for each look. All watching learners get the same offers.
- It picks one and sees the expert's first 3 actions there. The expert gets a new cue for that
  map.
- Given the choice, the full learner picks the situation with the largest
  [social information](framework.md#socially-informative-situations) for that look alone. Ties are
  drawn at random. In the random condition, one of the four is drawn at random.
- Unlike the foraging planner, the social information uses the full predicted probabilities of the
  expert's actions (softmax and $\varepsilon$), not only its best action.

**Foraging.**

- The learner then forages for one episode beside the same expert, on a new layout and map that it
  does not know. The expert has a new cue.
- Only what the learner believes about what the expert wants carries over.
- A watching learner forages the same new world separately after 1, 2 and 3 looks.
- All learners face the same world and the same expert actions, and draw their own actions from the
  same stream.
- Social curiosity is on for every learner that explains the expert. The random condition differs from
  the chosen one only in what the learner watched.
- In the third condition the full learner forages without any look. The learner given the preference
  also has no look, and is told what the expert wants before it forages. The solitary learner does
  not see the expert.

## Variants: a limited view of the expert

In the task above the learner sees every move of the expert wherever it stands, so where it walks
cannot change what it learns about the expert, and [social curiosity](framework.md#objective) adds
nearly the same value to every action. Three variants make what the learner sees depend on what it
does. They are switched on in `[learner]` (`view`, `view_radius`) and are only for foraging. The
default, `view = "all"`, is the task above. Configs: `configs/variants/near.toml` and
`configs/variants/watch.toml` and `configs/variants/near_watch.toml`.

| `view` | The learner sees the expert's move… |
| --- | --- |
| `all` | always (the paper) |
| `near` | only when, after both have moved, the expert is at most `view_radius` steps away (Manhattan distance on the grid; blocked cells do not hide; default 2) |
| `watch` | only in a step in which it takes a seventh action, **watch**: it stays where it is, pays the step cost, cannot eat, and sees that step's move |
| `near_watch` | only when it watches **and**, after both have moved, the expert is at most `view_radius` steps away; watching from too far shows nothing |

- **What is seen.** A seen move shows the expert's action and the cell it leads to. An unseen move
  shows nothing of the expert, not even where it is. The learner knows the expert moved.
- **Not seeing is evidence with `near`,** and with `near_watch` in a step in which the learner
  watched: it says the expert is now out of view. Otherwise (`watch`, or not watching) it says
  nothing, because it depends only on the learner's own action.
- **What the learner infers.** It keeps a joint belief over the 72 hypotheses and the expert's
  state (cell, patches visited, fed). An unseen move spreads that state with the expert's softmax
  policy and the share for unexplained actions; a seen move conditions on the action and cell. Without
  any unseen move this is the usual belief.
- **How it plans.** Each hypothesis and expert state still held is imagined taking its best
  actions, as before. Whether a future move is seen now depends on the learner's planned cell or
  action, so the planner follows the tree of beliefs that the learner's own path leads to. It is
  exact: nothing is pruned.
- **Social curiosity.** The social term is the information about everything hidden in the expert
  given the map: what it wants, its cue and, now, its state. `social_curiosity = false` leaves that
  out, as before.
- **Learners.** The reaction and frequency learners need every move and refuse a limited view. The
  learner without look-ahead plans as if it will see nothing more; it values watching as staying.
- **Tables.** `steps.csv` then also has `expert_seen`, and `expert_cell` is where the expert truly
  is, seen or not. The `action` of a watch is 6. The paper's analysis scripts assume every move is
  seen; `scripts/variants.py <results folder>` prints the numbers of a variant run instead.
