# Experimental tasks

## World learning

- **World.** A hub has three arms. A red, a blue, and an empty patch sit at the arm ends
  in an order drawn anew each episode. The main configuration gives the learner nine steps
  and uses arms of length three, so it can reach at most two patches per episode.
- **Expert.** In the main configuration it prefers red or blue with equal probability, drawn
  at the start of each run. It sees private cues that are right with probability 0.8 (its *cue accuracy*), so its beliefs can be wrong. In `expert_reliability`
  each run draws the accuracy from {0.6, 0.8, 0.95}, and the expert knows its own accuracy.
  It is visible within one edge through the noisy social channel (ε = 0.01). Its planning
  horizon is fixed at six steps.
- **Schedule.** Each episode is expert-present, expert-absent or expert-leaves (present for the
  first three steps in `expert_leaves`, set by `leave_after`).
- **Hypotheses.** Joint inference enumerates 324 hypotheses over the map, expert preference,
  and cues. There are 972 when expert cue accuracy is also inferred. Each hypothesis
  determines the map belief the expert would hold.
- **Agents.** Each is named by what it assumes about the expert.

  | Agent | Assumption |
  | --- | --- |
  | `aif_baseline` | never uses the expert |
  | `copier` | when the expert is present, waits one step at the hub, then follows the expert into the last corridor where it saw it if that patch is still unchecked; otherwise forages independently |
  | `preference_equal` | the expert wants red (162 hypotheses) |
  | `preference_inferred` | carries its posterior over the expert's preference across episodes and reconstructs the expert's private belief afresh from each episode's hypotheses |
  | `true_belief` | infers the preference but assumes the expert knows the map (control) |

  Two optional agent fields:

  | Field | Meaning |
  | --- | --- |
  | `own_cue_accuracy` | the learner gets private cues of its own about each episode's map, right with this probability, drawn independently of the expert's cues; it knows the accuracy, so only its starting map belief changes (E5) |
  | `reliability` | status of the expert's cue accuracy (E10): `equal` (default; assumes the nominal `cue_accuracy`), `given` (told the run's accuracy at run start, a declared record) or `inferred` (uniform prior over `expert_cue_accuracies`, carried across episodes jointly with P(expert prefers red)) |

- **Configs.** `main` (α = β = 1 learners, 9 steps); `main_bonus_off` (every learner at
  α = β = 0), `alpha_beta` (11 α/β settings for the joint target, plus the preference-only
  target at (1, 1)), `longer_episodes` and `longer_episodes_bonus_off` (12 steps),
  `expert_leaves` (additional analysis), `learner_cues` (own cues at 0.6, 0.8, 0.95),
  and `expert_reliability` (equal, given, or inferred cue accuracy at β = 0 and 1).
  The `shared_goal` and `low_cue_accuracy` variants are diagnostic configurations.
- **Probes** (`scripts/probe.py`, `social_learning.probes`) replay a finished folder:
  - `retained` (E7): after 10, 20 and 40 episodes, 5 evaluation episodes (fresh map and cues,
    the run's expert present throughout) are played twice, with the kept P(expert prefers red)
    and with it reset to 0.5, on the same streams.
  - `first_action` (E5): chosen expert-present episodes are replayed on their own streams from
    the knowledge the learner held, with the first action forced once to wait and once to the
    best move. The learner acts on its own afterwards. The branch that matches what the learner
    did reproduces the saved episode.

## Preference learning

- **World.** A hub with two corridors of length 5. Red and blue sit at depths
  $d_r, d_b \in \{1..5\}$ (25 layouts), known to both agents. Episodes have 20 steps and end
  on eating, choosing to stay, or reaching the step limit. Option values assume the agent
  keeps going until it arrives. The runner rejects configurations in which the probability
  of failing to reach depth 5 after one step spent waiting exceeds $10^{-3}$ for either ρ
  (at ρ = 0.6 and 20 steps it is $6.4\times10^{-4}$).
- **Preferences.** The expert has $c_E = (w, \kappa)$, drawn per run. The learner starts with its own preference $C_{F,0}$
  (`own_preference = [0.7, 0.1]` in the main configuration) and infers $c_E$ on a 101 × 101 grid
  over $[0,1]\times[0,0.5]$. Its acting preference $C_F$ is fixed except in the preference-adjustment experiment. Option values, with $s = 1/\rho$:

  $$U_r = w - \kappa s d_r, \qquad U_b = (1-w) - \kappa s d_b, \qquad U_\text{stay} = 0.$$

  The expert uses $c_E$ and the learner uses $C_F$.
- **Expert.** Native option-level policies with precision γ = 10: $p(k) = \mathrm{softmax}(\gamma U)$.
- **Regimes.** Three lines split the $(w,\kappa)$ plane into red, blue and stay regions:
  - red/blue: $w = \tfrac12 + \tfrac{\kappa s}{2}(d_r - d_b)$
  - red/stay: $w = \kappa s d_r$
  - blue/stay: $w = 1 - \kappa s d_b$

  Changing layouts rotates these lines, which is what identifies $c_E$.
- **Watching.** On expert-present episodes the learner may wait one step at the hub to see the
  expert's first-move symbol, at a cost of 0.02. The symbol records movement toward red,
  movement toward blue, or remaining at the hub. With fixed preferences it cannot change the
  learner's option values. The Bayesian learner favors watching when its expected information
  gain (EIG) times β exceeds the cost. This rule also applies in the preference-adjustment experiment,
  where the posterior can change the learner's option values. The layout is known, so varying
  α serves as a negative control.
- **Scoring.** Every predictor is scored on the same first-move symbol for each paired
  expert-present episode, using its predictive distribution before any update. The online
  conditional-logit predictor watches in every expert-present episode. The Bayesian learner
  updates only after watching, and the prior predictor's distribution stays fixed for a
  given layout. The evaluator stores the oracle score.
- **Agents.**

  | Agent | Explains the expert |
  | --- | --- |
  | `prior` | predicts from a fixed prior over preferences |
  | `copier` | predicts the first-move symbol from the layout and watches whenever the expert is present |
  | `dynamics_equal` | with the learner's own dynamics $\rho_L$ |
  | `dynamics_given` | with the expert's true $\rho_E$ (a reference, not learned) |

- **Variants.** `forced_watching` (every episode present and watched) is an implementation check against exact calculation.
- **Preference adjustment.** Each run has a task value $c^*$ that only the evaluator
  sees. A Bayesian learner with fixed mixing weight ω (configuration key `trust`) acts on
  $C_F = \omega\,\mathbb E_q[c_E] + (1-\omega)\,C_{F,0}$, with $C_{F,0}$ the prior mean
  (0.5, 0.25); ω = 0 (the default) never adopts the expert's preference. The `copier` with `act = "copy"` takes the option it
  saw the expert take, or else the one it predicts. Configs: `acquisition_aligned`
  ($c^* = c_E$), `acquisition_misaligned` ($c^*$ drawn from the prior) and
  `acquisition_mismatched` ($c^* = c_E$; ρ_E 0.9, ρ_L 0.6), each with `dynamics_equal` and
  `dynamics_given` at ω ∈ {0, 0.5, 1} and the copier. Scored by task utility (the evaluator's
  `task_utility`, `oracle_task_utility`, `task_regret`).
