"""``make_learner``, which builds any learner from its entry in a config."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from social_learning.agent import Agent, forager
from social_learning.baselines import CountsColours, ReadsReactions
from social_learning.env import RED, View, layouts
from social_learning.expert_model import Assumptions
from social_learning.model import Traits, forager_model
from social_learning.social import SocialLearner


def forager_traits(section: Mapping[str, Any], world: Mapping[str, Any]) -> Traits:
    """Traits from an ``[expert]`` or ``[learner]`` section of a config."""
    return Traits(
        accuracy=section["accuracy"],
        horizon=section["horizon"],
        gamma=section["precision"],
        food=world["food"],
        step=-world["step_cost"],
    )


_OPTIONS = {
    "alone": set(),
    "reads_reactions": set(),
    "counts_colours": set(),
    "explains": {
        "preference",
        "accuracy",
        "expert_horizon",
        "social_curiosity",
        "foresee_expert",
        "actual_accuracy",
        "watches",
    },
}
"""What an ``[[agents]]`` entry may set, for each kind of learner."""


def learner_view(settings: Mapping[str, Any]) -> View:
    """What learners see of the expert's moves: ``[learner] view`` and ``view_radius``.

    The default, ``all``, is the paper's task. A limited view is only for foraging.
    """
    learner = settings["learner"]
    view = View(learner.get("view", "all"), learner.get("view_radius", 2))
    if view.limited and settings["episode"] != "foraging":
        raise ValueError(f"view {view.kind!r} is only for foraging episodes")
    return view


def make_learner(entry: Mapping[str, Any], settings: Mapping[str, Any]) -> Agent:
    """The learner of one ``[[agents]]`` entry. For *explains* it states what is assumed about the
    expert, whose look-ahead is the learner's own unless stated, can override ``social_curiosity``,
    can state how often it takes the expert's cue to be right (``actual_accuracy``, if not
    ``accuracy``), and what it ``watches`` in choosing."""
    kind = entry["kind"]
    if kind not in _OPTIONS:
        raise ValueError(f"unknown kind of learner {kind!r}")
    unknown = set(entry) - {"name", "kind"} - _OPTIONS[kind]
    if unknown:
        raise ValueError(f"{entry['name']} has unknown settings {sorted(unknown)}")
    if "watches" in entry and entry["watches"] not in ("chosen", "random"):
        raise ValueError(f"{entry['name']}: watches is 'chosen' or 'random'")
    learner = {**settings["learner"], **entry, "accuracy": settings["learner"]["accuracy"]}
    traits = forager_traits(learner, settings["world"])
    layout = layouts()[0]  # replaced when the first episode begins
    if kind == "alone":
        return forager(layout, RED, traits)
    view = learner_view(settings)
    if view.limited and kind in ("reads_reactions", "counts_colours"):
        raise ValueError(f"{entry['name']}: a {kind} learner needs to see every move of the expert")
    if kind == "counts_colours":
        return CountsColours(layout)
    model = forager_model(layout, RED, traits)
    if kind == "reads_reactions":
        return ReadsReactions.new(model)
    assumed = replace(
        traits,
        accuracy=entry["accuracy"],
        horizon=entry.get("expert_horizon", traits.horizon),
    )
    assumptions = Assumptions(
        expert=assumed,
        preference=entry["preference"],
        unexplained=learner["unexplained"],
        foresee_expert=entry.get("foresee_expert", True),
        actual_accuracy=entry.get("actual_accuracy"),
    )
    return SocialLearner.new(model, assumptions, learner["social_curiosity"], view)
