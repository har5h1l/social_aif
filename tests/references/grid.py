"""Plain, slow reference for the v2 foraging task, written from the plan's rules.

It shares no code with ``src/``. Cells are ``(row, col)``. A layout is a tuple of the
three patch cells (2, 3 and 4 steps from the start). A map is a tuple of what those
three cells hold, in the same order. A belief over maps is a tuple in ``MAPS`` order.
A hypothesis about the expert is ``(map, expert's cue, wanted food)``.
"""

from functools import lru_cache
from itertools import combinations, permutations, product
from math import exp, log

SIZE = 5
BLOCKED = ((1, 1), (1, 3), (3, 1), (3, 3))
START = (2, 2)
STEPS = 9
FOOD = 4.0  # nats, as are the step cost and all information
STEP_COST = 0.08
GAMMA = 25.0
CONTENTS = ("red", "blue", "empty")
FOODS = ("red", "blue")
MAPS = tuple(permutations(CONTENTS))
ACTIONS = ("up", "left", "stay", "right", "down", "eat")
MOVES = {"up": (-1, 0), "left": (0, -1), "stay": (0, 0), "right": (0, 1), "down": (1, 0)}
TIE = 1e-10
SLIPS = (0.01, 0.05, 0.1, 0.2)

CELLS = tuple((row, col) for row in range(SIZE) for col in range(SIZE) if (row, col) not in BLOCKED)


# The grid.


def shifted(cell, action):
    row, col = MOVES[action]
    return (cell[0] + row, cell[1] + col)


@lru_cache(maxsize=None)
def distances(source):
    found = {source: 0}
    frontier = [source]
    while frontier:
        following = []
        for cell in frontier:
            for action in MOVES:
                neighbour = shifted(cell, action)
                if neighbour in CELLS and neighbour not in found:
                    found[neighbour] = found[cell] + 1
                    following.append(neighbour)
        frontier = following
    return found


def all_layouts():
    from_start = distances(START)
    layouts = []
    for trio in combinations(CELLS, 3):
        ordered = tuple(sorted(trio, key=lambda cell: from_start[cell]))
        if [from_start[cell] for cell in ordered] != [2, 3, 4]:
            continue
        if all(distances(a)[b] >= 2 for a, b in combinations(ordered, 2)):
            layouts.append(ordered)
    return tuple(layouts)


def tour_length(layout):
    return min(
        distances(START)[a] + distances(a)[b] + distances(b)[c] for a, b, c in permutations(layout)
    )


def task_layouts():
    return tuple(layout for layout in all_layouts() if tour_length(layout) >= STEPS)


def allowed(layout, cell):
    actions = []
    for action in ACTIONS:
        if action == "eat":
            if cell in layout:
                actions.append(action)
        elif shifted(cell, action) in CELLS:
            actions.append(action)
    return tuple(actions)


def move(cell, action):
    return cell if action == "eat" else shifted(cell, action)


def holds(layout, world_map, cell):
    """What the patch at ``cell`` holds, or None away from the patches."""
    return world_map[layout.index(cell)] if cell in layout else None


# Numbers.


def entropy(probabilities):
    return -sum(p * log(p) for p in probabilities if p > 0)


def softmax(values, gamma):
    best = max(values.values())
    weights = {key: exp(gamma * (value - best)) for key, value in values.items()}
    total = sum(weights.values())
    return {key: weight / total for key, weight in weights.items()}


def softmax_mean(values, gamma):
    """The expected value of a softmax choice."""
    return sum(p * values[a] for a, p in softmax(values, gamma).items())


def best_action(values):
    top = max(values.values())
    return next(a for a in ACTIONS if a in values and values[a] >= top - TIE)


def normalised(weights):
    total = sum(weights)
    if not total > 0:
        raise ValueError("impossible evidence")
    return tuple(weight / total for weight in weights)


# Cue and map beliefs.


def cue_likelihood(expert_cue, world_map, accuracy):
    return accuracy if expert_cue == world_map else (1 - accuracy) / 5


def cue_belief(expert_cue, accuracy):
    """p(map | expert_cue) under a uniform map prior."""
    return normalised([cue_likelihood(expert_cue, x, accuracy) for x in MAPS])


def seen(layout, belief, cell, content):
    return normalised(
        [p if holds(layout, x, cell) == content else 0.0 for p, x in zip(belief, MAPS)]
    )


def content_probabilities(layout, belief, cell):
    if cell not in layout:
        return {None: 1.0}
    masses = {}
    for p, world_map in zip(belief, MAPS):
        if p > 0:
            content = holds(layout, world_map, cell)
            masses[content] = masses.get(content, 0.0) + p
    return masses


# The forager with nobody to watch.


@lru_cache(maxsize=None)
def forager_q(layout, wants, cell, belief, steps, gamma=GAMMA, pymdp=False):
    """Action values with ``steps`` steps of look-ahead left.

    Future choices are averaged over the forager's softmax with precision ``gamma``. With ``pymdp``
    they are averaged as pymdp does it: it has no mask, so its average runs over all six actions and
    an impossible one leaves the agent where it is, which makes it one more "stay".
    """
    values = {}
    for action in allowed(layout, cell):
        target = move(cell, action)
        outcomes = content_probabilities(layout, belief, target)
        value = -STEP_COST + entropy(outcomes.values())
        for content, p in outcomes.items():
            if action == "eat" and content == wants:
                value += p * FOOD
                continue
            after = belief if content is None else seen(layout, belief, target, content)
            value += p * forager_value(layout, wants, target, after, steps - 1, gamma, pymdp)
        values[action] = value
    return values


def forager_value(layout, wants, cell, belief, steps, gamma, pymdp):
    if steps == 0:
        return 0.0
    values = forager_q(layout, wants, cell, belief, steps, gamma, pymdp)
    if pymdp:
        values = {a: values.get(a, values["stay"]) for a in ACTIONS}
    return softmax_mean(values, gamma)


def success(layout, cell, belief, steps, gamma=GAMMA, wants="red"):
    """Exact probability that the softmax forager eats its food in ``steps`` steps.

    It plans as far as the episode goes.
    """

    @lru_cache(maxsize=None)
    def chance(cell, belief, steps):
        if steps == 0:
            return 0.0
        values = forager_q(layout, wants, cell, belief, steps, gamma)
        total = 0.0
        for action, probability in softmax(values, gamma).items():
            target = move(cell, action)
            for content, p in content_probabilities(layout, belief, target).items():
                if action == "eat" and content == wants:
                    total += probability * p
                    continue
                after = belief if content is None else seen(layout, belief, target, content)
                total += probability * p * chance(target, after, steps - 1)
        return total

    return chance(cell, belief, steps)


# The expert, as the learner models it.


def expert_belief(layout, hypothesis, visited, accuracy):
    world_map, expert_cue, _ = hypothesis
    belief = cue_belief(expert_cue, accuracy)
    for cell in sorted(visited):
        belief = seen(layout, belief, cell, holds(layout, world_map, cell))
    return belief


def expert_values(layout, hypothesis, cell, visited, t, accuracy=0.7, horizon=STEPS):
    """The expert's action values after ``t`` steps of the episode."""
    belief = expert_belief(layout, hypothesis, visited, accuracy)
    steps = min(horizon, STEPS - t)
    return forager_q(layout, hypothesis[2], cell, belief, steps)


def expert_policy(
    layout,
    hypothesis,
    cell,
    visited,
    done,
    t,
    accuracy=0.7,
    horizon=STEPS,
    gamma=GAMMA,
):
    if done:
        return {a: float(a == "stay") for a in allowed(layout, cell)}
    values = expert_values(layout, hypothesis, cell, visited, t, accuracy, horizon)
    return softmax(values, gamma)


# The learner's belief about the expert: all 72 hypotheses, one by one.


class Watcher:
    """What a learner knows after some steps of one episode."""

    def __init__(
        self,
        layout,
        p_red=0.5,
        accuracy=0.7,
        horizon=STEPS,
        gamma=GAMMA,
        epsilon=0.01,
        wants=FOODS,
    ):
        self.layout = layout
        self.accuracy = accuracy
        self.horizon = horizon
        self.gamma = gamma
        self.epsilon = epsilon
        self.cell = START
        self.expert_cell = START
        self.visited = frozenset()
        self.t = 0
        preference = {"red": p_red, "blue": 1 - p_red}
        if len(wants) == 1:
            preference = {wants[0]: 1.0}
        self.weights = {}
        for x, m, w in product(MAPS, MAPS, wants):
            weight = preference[w] / 6 * cue_likelihood(m, x, accuracy)
            self.weights[(x, m, w)] = weight
        self.done = {h: False for h in self.weights}
        self._normalise()

    def _normalise(self):
        keys = list(self.weights)
        values = normalised([self.weights[h] for h in keys])
        self.weights = dict(zip(keys, values))

    def likelihood(self, hypothesis):
        """P(action | hypothesis) for every action allowed at the expert's cell."""
        policy = expert_policy(
            self.layout,
            hypothesis,
            self.expert_cell,
            self.visited,
            self.done[hypothesis],
            self.t,
            self.accuracy,
            self.horizon,
            self.gamma,
        )
        uniform = self.epsilon / len(policy)
        return {a: (1 - self.epsilon) * p + uniform for a, p in policy.items()}

    def predict(self):
        total = {a: 0.0 for a in allowed(self.layout, self.expert_cell)}
        for h, weight in self.weights.items():
            if weight > 0:
                for action, p in self.likelihood(h).items():
                    total[action] += weight * p
        return total

    def see_expert(self, action):
        for h, weight in self.weights.items():
            if weight > 0:
                self.weights[h] = weight * self.likelihood(h).get(action, 0.0)
        self._normalise()
        for h in self.weights:
            x, _, w = h
            if action == "eat" and holds(self.layout, x, self.expert_cell) == w:
                self.done[h] = True
        self.expert_cell = move(self.expert_cell, action)
        if self.expert_cell in self.layout:
            self.visited = self.visited | {self.expert_cell}
        self.t += 1

    def see_own(self, cell, content):
        self.cell = cell
        if content is None:
            return
        for h in self.weights:
            if holds(self.layout, h[0], cell) != content:
                self.weights[h] = 0.0
        self._normalise()

    def marginal(self, index):
        total = {}
        for h, weight in self.weights.items():
            total[h[index]] = total.get(h[index], 0.0) + weight
        return total

    def imagined_walk(self, hypothesis, depth):
        """The expert's next ``depth`` actions if it always takes its best one."""
        cell, visited = self.expert_cell, self.visited
        done = self.done[hypothesis]
        actions = []
        for t in range(self.t, self.t + depth):
            if done:
                action = "stay"
            else:
                values = expert_values(
                    self.layout,
                    hypothesis,
                    cell,
                    visited,
                    t,
                    self.accuracy,
                    self.horizon,
                )
                action = best_action(values)
                if action == "eat":
                    done = holds(self.layout, hypothesis[0], cell) == hypothesis[2]
            cell = move(cell, action)
            if cell in self.layout:
                visited = visited | {cell}
            actions.append(action)
        return tuple(actions)


# The watching learner's planner. The learner wants red.


class Planner:
    def __init__(self, watcher, depth, social_curiosity=True):
        self.layout = watcher.layout
        self.depth = depth
        self.social_curiosity = social_curiosity
        self.cell = watcher.cell
        self.weights = {h: w for h, w in watcher.weights.items() if w > 0}
        self.walks = {h: watcher.imagined_walk(h, depth) for h in self.weights}
        self.cache = {}

    def mass(self, hypotheses):
        return sum(self.weights[h] for h in hypotheses)

    def observation(self, hypothesis, k, target):
        return (self.walks[hypothesis][k], holds(self.layout, hypothesis[0], target))

    def groups(self, k, target, alive):
        groups = {}
        for h in alive:
            groups.setdefault(self.observation(h, k, target), []).append(h)
        return {o: tuple(members) for o, members in groups.items()}

    def eats_red(self, cell, action, alive):
        return action == "eat" and holds(self.layout, alive[0][0], cell) == "red"

    def information(self, k, target, alive):
        """(environmental, social, total) of the next observation."""
        total_mass = self.mass(alive)
        groups = self.groups(k, target, alive)
        total = entropy([self.mass(g) / total_mass for g in groups.values()])
        social = 0.0
        for x in MAPS:
            same_map = [h for h in alive if h[0] == x]
            if same_map:
                inner = self.groups(k, target, same_map)
                p_x = self.mass(same_map) / total_mass
                social += p_x * entropy(
                    [self.mass(g) / self.mass(same_map) for g in inner.values()]
                )
        return total - social, social, total

    def q(self, k=0, cell=None, alive=None):
        cell = self.cell if cell is None else cell
        alive = tuple(self.weights) if alive is None else alive
        values = {}
        for action in allowed(self.layout, cell):
            if self.eats_red(cell, action, alive):
                values[action] = FOOD - STEP_COST
                continue
            target = move(cell, action)
            environmental, social, _ = self.information(k, target, alive)
            value = -STEP_COST + environmental + self.social_curiosity * social
            if k + 1 < self.depth:
                total_mass = self.mass(alive)
                for group in self.groups(k, target, alive).values():
                    share = self.mass(group) / total_mass
                    value += share * self.value(k + 1, target, group)
            values[action] = value
        return values

    def value(self, k, cell, alive):
        key = (k, cell, alive)
        if key not in self.cache:
            self.cache[key] = softmax_mean(self.q(k, cell, alive), GAMMA)
        return self.cache[key]

    # Brute force: the best of every contingent plan, each scored from whole trajectories. It is what
    # a planner with a very high precision finds.

    def plans(self, k, cell, alive, limit):
        for action in allowed(self.layout, cell):
            if self.eats_red(cell, action, alive) or k + 1 == self.depth:
                yield (action, {})
                continue
            target = move(cell, action)
            groups = self.groups(k, target, alive)
            branches = []
            count = 1
            for group in groups.values():
                branch = list(self.plans(k + 1, target, group, limit))
                count *= len(branch)
                if count > limit:
                    raise OverflowError("too many plans")
                branches.append(branch)
            for chosen in product(*branches):
                yield (action, dict(zip(groups, chosen)))

    def plan_value(self, plan):
        total_mass = self.mass(self.weights)
        reward = 0.0
        joint = {}
        for h, weight in self.weights.items():
            p = weight / total_mass
            node, cell, trajectory = plan, self.cell, []
            for k in range(self.depth):
                action, children = node
                if self.eats_red(cell, action, (h,)):
                    reward += p * (FOOD - STEP_COST)
                    trajectory.append("ate red")
                    break
                reward -= p * STEP_COST
                cell = move(cell, action)
                observation = self.observation(h, k, cell)
                trajectory.append(observation)
                if k + 1 < self.depth:
                    node = children[observation]
            key = (h[0], tuple(trajectory))
            joint[key] = joint.get(key, 0.0) + p
        trajectories, maps = {}, {}
        for (x, trajectory), p in joint.items():
            trajectories[trajectory] = trajectories.get(trajectory, 0.0) + p
            maps[x] = maps.get(x, 0.0) + p
        total = entropy(trajectories.values())
        social = entropy(joint.values()) - entropy(maps.values())
        return reward + (total - social) + self.social_curiosity * social

    def brute_q(self, limit=200_000):
        values = {}
        for plan in self.plans(0, self.cell, tuple(self.weights), limit):
            value = self.plan_value(plan)
            values[plan[0]] = max(value, values.get(plan[0], value))
        return values


# Reads reactions: 48 hypotheses (map, colour eaten, slip rate).


def visits(layout, trace, start=START):
    """Evidence from the expert's ``(cell, ate)`` steps: ``(cell, ate)`` per visit."""
    evidence = []
    previous, fed = start, False
    for cell, ate in trace:
        if cell != previous:
            if previous in layout and not fed:
                evidence.append((previous, False))
            previous, fed = cell, False
        if ate and not fed:
            evidence.append((cell, True))
            fed = True
    return evidence


def reads_belief(layout, evidence, own_checks=(), colour_slip=None):
    """Belief over (map, colour, slip). ``own_checks`` are ``(cell, content)``."""
    if colour_slip is None:
        colour_slip = {(c, s): 1 / 8 for c in FOODS for s in SLIPS}
    keys = [(x, c, s) for x in MAPS for c in FOODS for s in SLIPS]
    weights = []
    for x, colour, slip in keys:
        weight = colour_slip[(colour, slip)] / 6
        for cell, content in own_checks:
            weight *= holds(layout, x, cell) == content
        for cell, ate in evidence:
            p_eat = 1 - slip if holds(layout, x, cell) == colour else slip
            weight *= p_eat if ate else 1 - p_eat
        weights.append(weight)
    return dict(zip(keys, normalised(weights)))
