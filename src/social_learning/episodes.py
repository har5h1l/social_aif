"""The episodes of the task and the worlds they happen in.

- ``walk``: the expert forages alone. It ignores the learner, so its walk is drawn first.
  ``expert_walk`` gives the walk of the config's ``kind`` of expert, which may follow a rule instead
  (``scripted``, ``smells_food``, ``ignores_food``).
- ``forage``: a learner forages beside a walk (foraging and choosing).
- ``watched`` and ``replay``: a learner sees a walk on a map it knows (watching and glimpses).

Learners receive an ``Observation`` and never a ``World``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from social_learning.agent import Agent, Forager, forager
from social_learning.configs import stream_rng
from social_learning.env import (
    CELLS,
    DISTANCE,
    EAT,
    MAPS,
    NO_CUE,
    NO_PATCH,
    START,
    STAY,
    ForagingEnv,
    Layout,
    Observation,
    World,
    destination,
    layouts,
    toward,
)
from social_learning.learners import forager_traits

EXPERT_KINDS = ("forager", "scripted", "smells_food", "ignores_food")
"""What ``[expert] kind`` may be. The first, the default, plans; the others follow a rule."""

SMELL_REACH = 2
"""How many steps away an expert that smells food smells a patch."""


@dataclass(frozen=True)
class Step:
    """One step of an episode as the learner lived it. The first has no action."""

    action: int | None
    observation: Observation
    belief: Any


# ---- Episodes ----


def walk(expert: Forager, world: World, steps: int, rng: np.random.Generator) -> list[int]:
    """The expert's actions. Once it has eaten what it wants it stays where it is."""
    assert world.expert_cue is not None
    env = ForagingEnv(
        world.layout, world.contents, wants=world.expert_wants, cue=world.expert_cue, steps=steps
    )
    expert = expert.begin(world.layout)
    belief = expert.infer_states(env.reset(), expert.prior())
    actions = []
    while not env.done:
        q_pi, _ = expert.infer_policies(belief)
        action = expert.sample_action(q_pi, rng)
        prior = expert.update_empirical_prior(action, belief)
        belief = expert.infer_states(env.step(action), prior)
        actions.append(action)
    return _then_stay(actions, steps)


def _then_stay(actions: list[int], steps: int) -> list[int]:
    return actions + [STAY] * (steps - len(actions))


# ---- Experts that follow a rule ----
# They hold no beliefs and do not plan.


def habit_move(cell: int, target: int) -> int:
    """The move of a fixed habit: the first of up, left, right, down that gets closer."""
    return int(np.flatnonzero(toward(cell, target))[0])


def scripted(world: World, steps: int) -> list[int]:
    """Walks to the patch its cued map says holds its food, while that can still hold it.

    Otherwise it goes to the nearest patch that can, given every patch it has seen. It eats only
    its own food.
    """
    assert world.expert_cue is not None
    wants = world.expert_wants
    env = ForagingEnv(world.layout, world.contents, wants=wants, cue=NO_CUE, steps=steps)
    observation = env.reset()
    cued = list(MAPS[world.expert_cue]).index(wants)
    could = np.ones(len(MAPS), dtype=bool)  # maps that fit every patch it has seen
    actions: list[int] = []
    while not env.done:
        if observation.patch != NO_PATCH:
            could &= MAPS[:, world.layout.index(observation.cell)] == observation.patch
        if observation.patch == wants:
            action = EAT
        else:
            places = np.flatnonzero((MAPS[could] == wants).any(axis=0))
            distance = DISTANCE[observation.cell, list(world.layout)]
            goal = cued if cued in places else places[np.argmin(distance[places])]
            action = habit_move(observation.cell, world.layout[goal])
        observation = env.step(action)
        actions.append(action)
    return _then_stay(actions, steps)


def smells_food(world: World, steps: int) -> list[int]:
    """Has no cue. It goes to its food once it smells it, within ``SMELL_REACH`` steps.

    Until then every patch it smells is ruled out, and it goes to the nearest one that is not.
    """
    food = world.layout[list(MAPS[world.contents]).index(world.expert_wants)]
    cell, left = START, list(world.layout)
    actions: list[int] = []
    while len(actions) < steps:
        if cell == food:
            actions.append(EAT)
            break
        if DISTANCE[cell, food] <= SMELL_REACH:
            target = food
        else:
            left = [patch for patch in left if DISTANCE[cell, patch] > SMELL_REACH]
            target = min(left, key=lambda patch: int(DISTANCE[cell, patch]))
        actions.append(habit_move(cell, target))
        cell = destination(cell, actions[-1])
    return _then_stay(actions, steps)


def ignores_food(steps: int, rng: np.random.Generator) -> list[int]:
    """Walks to one random open cell after another and never eats."""
    cell, target, actions = START, START, []
    for _ in range(steps):
        if cell == target:
            others = [other for other in range(CELLS) if other != cell]
            target = others[int(rng.integers(len(others)))]
        actions.append(habit_move(cell, target))
        cell = destination(cell, actions[-1])
    return actions


def expert_kind(settings: Mapping[str, Any]) -> str:
    kind: str = settings["expert"].get("kind", "forager")
    if kind not in EXPERT_KINDS:
        raise ValueError(f"unknown kind of expert {kind!r}")
    return kind


def expert_walk(
    settings: Mapping[str, Any], world: World, steps: int, rng: np.random.Generator
) -> list[int]:
    """The walk of the config's expert in one world."""
    kind = expert_kind(settings)
    if kind == "scripted":
        return scripted(world, steps)
    if kind == "smells_food":
        return smells_food(world, steps)
    if kind == "ignores_food":
        return ignores_food(steps, rng)
    traits = forager_traits(settings["expert"], settings["world"])
    return walk(forager(layouts()[0], world.expert_wants, traits), world, steps, rng)


def forage(
    env: ForagingEnv, learner: Agent, expert_actions: list[int], rng: np.random.Generator
) -> tuple[list[Step], Any]:
    """A learner forages beside an expert. Returns its steps and what it has become."""
    observation = env.reset()
    belief = learner.infer_states(observation, learner.prior())
    steps = [Step(None, observation, belief)]
    while not env.done:
        q_pi, _ = learner.infer_policies(belief)
        action = learner.sample_action(q_pi, rng)
        prior = learner.update_empirical_prior(action, belief)
        observation = env.step(action, expert_actions[env.taken])
        belief = learner.infer_states(observation, prior)
        steps.append(Step(action, observation, belief))
    return steps, learner.learn(belief)


def watched(cue: int, expert_actions: Iterable[int], steps: int) -> list[Observation]:
    """What a learner that stays at the start sees of an expert, on a map given as its cue."""
    first = Observation(START, NO_PATCH, steps, cue=cue)
    return [first] + [
        Observation(START, NO_PATCH, steps - taken, expert_action=action)
        for taken, action in enumerate(expert_actions, start=1)
    ]


def replay(
    learner: Agent, steps: Iterable[tuple[int | None, Observation]]
) -> tuple[list[Step], Any]:
    """Pass actions and observations through a learner without letting it choose."""
    belief, lived = learner.prior(), []
    for action, observation in steps:
        prior = belief if action is None else learner.update_empirical_prior(action, belief)
        belief = learner.infer_states(observation, prior)
        lived.append(Step(action, observation, belief))
    return lived, learner.learn(belief)


# ---- Worlds ----


def draw_cue(contents: int, accuracy: float, uniform: float) -> int:
    """The map an agent's cue shows: the true one with probability ``accuracy``, else another.

    One uniform number serves every accuracy, so agents that differ only in it are paired.
    """
    if uniform < accuracy:
        return contents
    others = [other for other in range(len(MAPS)) if other != contents]
    share = (uniform - accuracy) / (1.0 - accuracy)
    return others[min(int(share * len(others)), len(others) - 1)]


def draw_expert_cue(settings: Mapping[str, Any], contents: int, uniform: float) -> int | None:
    """The map the config's expert is cued with, or None for a kind that has no cue."""
    if expert_kind(settings) in ("smells_food", "ignores_food"):
        return None
    return draw_cue(contents, settings["expert"]["accuracy"], uniform)


def world_layouts(settings: Mapping[str, Any]) -> tuple[Layout, ...]:
    """The layouts episodes are drawn from. Saved layout numbers are places in this list."""
    return layouts(all_checkable=settings["world"]["all_layouts"])


def draw_world(settings: Mapping[str, Any], seed: int, key: str) -> World:
    """The truth of one episode. Draws depend on the seed and the episode, never on a setting."""
    root = settings["run"]["root_seed"]

    def draw(channel: str, key: str = key) -> np.random.Generator:
        return stream_rng(root, key, channel)

    available = world_layouts(settings)
    contents = int(draw("map").integers(len(MAPS)))
    # "memory" and "own_belief" are the streams of the two cues: renaming them changes every draw.
    return World(
        layout=available[int(draw("layout").integers(len(available)))],
        contents=contents,
        expert_cue=draw_expert_cue(settings, contents, draw("memory").random()),
        expert_wants=int(draw("preference", str(seed)).integers(2)),
        learner_cue=draw_cue(
            contents, settings["learner"]["accuracy"], draw("own_belief").random()
        ),
    )
