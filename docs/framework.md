# Framework

A learner forages or watches beside an expert. The expert wants something, has a *cue* about the
world (a hint that may be wrong), plans and acts. The learner has to work out what the expert wants
and which cue it got from what the expert does. [The task](tasks.md) gives the concrete world and
rules. The names of learners in *italics* are [defined here](experiments.md#learners).

## Structural synchrony

The learner assumes that the expert's model has the same structure as its own: the expert wants,
believes, plans and acts as a forager of the same kind. Shared structure is not shared content. The
expert may want something else and may have got a wrong cue.

This is the learner's assumption, not a fact about the expert. In
[Experiment 4](experiments.md#experiments) some experts are built differently.

In code, one function, `forager_model`, builds the A, B, C and D of every forager. The expert and the
solitary learner are one class, `Forager`: pymdp updates its beliefs and our planner chooses. A
learner that explains the expert (`SocialLearner`) uses the same model twice, once for itself and once
as its model of the expert (`expert_model.py`).

Each part of the expert's model has one of three statuses in the learner's explanation:
**inferred**, **equal** to the learner's own, or **given** (told to the learner).

| Part of the expert | Main learner (the full learner) |
| --- | --- |
| What it wants: red or blue food | inferred |
| Which map its cue shows | inferred |
| How accurate its cue is | given: the usual expert's value |
| How sure it is of its cue (its A matrix) | given: the usual expert's value |
| How many steps it looks ahead | given: the usual expert's value |
| What food, a step and information about the map are worth to it | equal to the learner's own |
| Choice precision $\gamma$ | equal to the learner's own |

The **accuracy** A of a cue is the probability that it shows the true map. The task sets both rows
about the cue with one number. The learner can hold them apart: in code, `accuracy` is how accurate
the expert takes its cue to be, and `actual_accuracy` is how often the learner takes it to be right.

Other learners change these statuses. For example, a learner can take what the expert wants to be
equal to its own, or assume a wrong accuracy. [Experiments](experiments.md#learners) lists them.
Fixed assumptions never change during a run.
The given values are true of the usual expert, and wrong beside some experts of Experiment 4.

## Hypotheses

One hypothesis $h = (w, x, m)$ holds three things:

- $w$: what the expert wants (red or blue);
- $x$: the map, which says what each of the three patches holds (six maps);
- $m$: the map the expert's cue shows (six maps).

This gives 72 hypotheses. The learner keeps the exact joint belief $q(h)$. It conditions on each
expert action and each patch it sees, in the log domain. Under each hypothesis, the learner's model
of the expert gives a probability for every action.

The map and the expert's cue are redrawn each episode. Only the belief about $w$ carries over.

## Objective

Every agent that plans minimises expected free energy, summed over the future steps of a policy $\pi$:

$$G(\pi) = -\,\mathbb{E}[\ln P(o \mid C)] \;-\; I(x, z; o)$$

- $o$ is what the agent will observe: its own patch, whether it has eaten, and the expert's actions.
- $C$ holds the preferences, in nats (natural-log units): eating the wanted food is worth 4 and each
  step costs 0.08. The small step cost says that walking is a little tiring.
- $x$ is the map. $z = (w, m)$ is the hidden part of the expert: what it wants and the map its cue
  shows.
- $I(x, z; o)$ is the **epistemic value**: the information that $o$ is expected to give about
  everything hidden. It counts fully, in the same units as the preferences.

The chain rule splits the epistemic value into two parts:

$$I(x, z; o) = I(x; o) + I(z; o \mid x)$$

- $I(x; o)$ is the **environmental** epistemic value: information about the map, including what the
  expert reveals about it.
- $I(z; o \mid x)$ is the **social** epistemic value: what is left to learn about the expert once
  the map is known.

**Social curiosity** is on or off. When it is on, $G$ is as above. When it is off, the social term
$I(z; o \mid x)$ is left out. Only a learner that explains the expert has this term. A solitary
forager has nobody to learn about. The expert has no model of the learner, so it has only the
environmental term.

In code, the switch is `social_curiosity`.

When the learner sees every move of the expert, as in the paper, what it will learn about the expert
does not depend on where it walks, so the social term can hardly steer its choices. In the
[variants with a limited view](tasks.md#variants-a-limited-view-of-the-expert) it does: the
expert's current state (its cell, the patches it has visited, whether it has eaten) becomes hidden
too, and $z$ then includes it. The social term is $I(z; o \mid x)$ with this larger $z$.

The planner works backward from the last step. Let $b$ be the belief, $b'$ the updated belief, $a$ an
action, $h$ the number of steps left, $r(o)$ the value of the food in $o$ and $c$ the step cost. The
action value of a learner with social curiosity is

$$Q_h(b, a) = \mathbb{E}[r(o)] - c + I(x; o \mid a) + I(z; o \mid x, a)
  + \mathbb{E}_o\Big[\sum_{a'} P_{h-1}(a' \mid b')\, Q_{h-1}(b', a')\Big]$$

An agent chooses with a softmax over the actions possible in its cell,
$P_h(a \mid b) \propto \exp(\gamma\, Q_h(b, a))$, with choice precision $\gamma = 25$. It expects to
choose the same way later, so the planner averages future choices over the same softmax. This is
the usual recursion of sophisticated inference.

The planner imagines two things. It imagines the learner's own future beliefs, which is the
sophisticated part. It also imagines what the expert will do under each hypothesis, using the
learner's model of the expert. For planning, the imagined expert takes its best action. For
inference, the learner uses the expert's softmax probabilities. The best action keeps planning over
nine steps small: each hypothesis then predicts one sequence of expert moves.

## The same moves, opposite worlds

Call "exchange red and blue" $\sigma$. It changes what the expert wants, the map and the expert's
cue: $\sigma h = (\sigma w, \sigma x, \sigma m)$.

**Proposition 1.** Before the learner sees a red or blue patch, on an unknown map, every sequence of
expert actions has the same probability under "wants $w$, map $x$" as under "wants $\sigma w$, map
$\sigma x$".

**Proof sketch.**

1. The expert's model treats red and blue alike. Exchanging the colours in what it wants and in what
   its cue shows leaves its values, and therefore its action probabilities, unchanged in every cell.
2. So each action has the same probability under $h$ and $\sigma h$. The share given to unexplained
   actions (below) is the same for both.
3. The chance that the expert's cue shows $m$ on map $x$ depends only on whether $m = x$. So
   $P(\sigma m \mid \sigma x) = P(m \mid x)$.
4. Multiply over the actions and sum over $m$. The two likelihoods are equal.

**Consequences.** With a uniform starting belief about the map and equal odds on the two
preferences, watching alone leaves the belief about what the expert wants at 1/2. It also leaves the
belief in the true map at 1/2 or less, because $x$ and $\sigma x$ stay equally probable. Seeing a red
or blue patch, or knowing the map in advance, breaks the tie. Seeing the empty patch does not,
because $\sigma$ leaves the empty patch in place.

## The same moves, the same mind, different worlds

Two explanations can also differ in how far they trust the expert. Let there be $N = 6$ maps, and let
$r$ be how often an explanation takes the expert's cue to be right, with wrong cues spread evenly over
the other $N - 1$ maps. Write $a$ for a sequence of expert moves.

**Proposition 2.** Take two explanations that agree on how the expert acts given what it wants and
what its cue shows, and differ only in $r$. Let both start from the same belief about what the expert
wants and a uniform belief about the map, independent of it. Until the expert reaches a patch, and
while the learner has checked no patch itself, both give every $a$ the same probability and hold the
same belief about $(w, m)$. Their beliefs about the map differ:

$$q_r(x) - \frac{1}{N} = \frac{N r - 1}{N - 1} \left( q(m = x) - \frac{1}{N} \right),$$

where $q(m = x)$ is the shared belief, after $a$, that the cue shows map $x$.

**Proof sketch.**

1. Whatever $r$ is, the chance that the cue shows $m$, over all maps, is
   $\frac{1}{N} \left( r + (N - 1) \frac{1 - r}{N - 1} \right) = \frac{1}{N}$. So the starting belief about
   $(w, m)$ does not depend on $r$.
2. Until the expert reaches a patch, it has seen nothing of the map, so its moves depend on $w$ and
   $m$ only. The share for unexplained actions is the same in both. So the probability of $a$, and the
   belief about $(w, m)$ after it, do not depend on $r$.
3. With a uniform belief about the map, $P(x \mid m)$ is $r$ if $x = m$ and $\frac{1 - r}{N - 1}$
   otherwise. So $q_r(x) = r\, q(m = x) + \frac{1 - r}{N - 1} \left(1 - q(m = x)\right)$. Subtract
   $\frac{1}{N}$ and collect terms.

**Consequences.**

- **Same moves, same mind, different world.** Here neither the expert's moves nor what the learner
  concludes about the expert can tell the two explanations apart.
- **How far to trust the cue is an assumption.** With $r > 1/6$, the map that the cue probably shows
  is also the most probable map. With $r = 1/6$, the moves say nothing about the map. With $r < 1/6$,
  the ranking of the maps reverses.
- **Which learners it covers.** The mind-only learner differs from the full learner in $r$ alone
  ($r = 1/6$, against 0.7). The proposition holds fixed how sure the expert is of its own cue. The
  true-belief learner changes that too, so the proposition does not cover it.
- **What breaks the tie.** The expert reaching a patch, because what it does there depends on what is
  there, or the learner checking a patch.
- **The conditions matter.** The proof uses equally likely maps and evenly spread wrong cues.

## Socially informative situations

Some places to watch the expert tell the learner more about it than others. A **situation**
$s = (\ell, x)$ is a layout $\ell$ with known contents $x$. Let $q(z)$ be the learner's belief about
the expert before watching, and $o_{1:k}$ the expert's first $k$ actions in $s$, as the learner's
model of the expert predicts them.

**Definition.** The **social information** of a situation is

$$S(s; q) = I_q(z; o_{1:k} \mid x) = H\big[P(o_{1:k} \mid s)\big]
  - \mathbb{E}_{q(z)}\, H\big[P(o_{1:k} \mid z, s)\big].$$

The situation is **socially informative** for this learner if $S(s; q) > 0$, and more informative than
another if its $S$ is larger.

- **What it means.** $S$ is how much watching is expected to change the learner's belief about the
  expert. It is zero exactly when every $z$ the learner holds possible predicts the same actions.
- **It isolates the social term.** The learner knows $x$, so $I(x; o) = 0$ and only social epistemic
  value can tell situations apart. The curious learner in `choosing` picks the offer with the
  largest $S$.
- **Size matters more than the threshold.** Most situations tell the learner something, so the useful
  comparison is which one has the larger $S$.
- **It depends on the learner.** $S$ changes with $q$: once the learner is sure what the expert wants,
  watching tells it little more about that. It also uses the learner's model of the expert, which
  may be wrong.
- **It has two parts**, what the expert wants and which cue it got:
  $S = I(w; o_{1:k} \mid x) + I(m; o_{1:k} \mid x, w)$. The learner uses the sum. Only the first part
  is useful later, because the cue is redrawn on every map.

**Why the map must be known.** By Proposition 1, with a uniform belief about the map and equal
odds on the two preferences, watching alone gives $I(w; o_{1:k}) = 0$ in every layout: no place tells
the learner what the expert wants. Once the map is known, $I(w; o_{1:k} \mid x)$ can be positive.

In code, $S$ is `glimpse_information` in `expert_model.py`. We say "situation" because "state" already means
a hidden state of the model.

## An imperfect explanation

The learner does not treat its explanation of the expert as perfect. For each expert action $a$ and
each hypothesis $h$,

$$P(a \mid h) = (1 - \varepsilon)\, P_{\text{like me}}(a \mid h) + \frac{\varepsilon}{n}, \qquad \varepsilon = 0.01,$$

where $P_{\text{like me}}$ is what the learner's model of the expert predicts and $n$ is the number of
actions possible in the expert's cell. With probability $\varepsilon$ the expert does something the
explanation does not cover, and then every possible action is equally likely.

- The share belongs to the learner. The simulated expert never uses it.
- Every learner that explains the expert has the same $\varepsilon$.
- A wrong fixed assumption could otherwise make real evidence impossible. With $\varepsilon$, the
  learner is surprised, keeps its assumption and holds the best explanation it still can.
- **It is not a probability floor.** It is part of the generative model, the probabilities still sum
  to 1, and nothing is clipped. A hypothesis that the learner's own patches rule out stays at zero.
  Evidence that is impossible all the same raises an error.
- It also limits how much a single expert action can count as evidence.
