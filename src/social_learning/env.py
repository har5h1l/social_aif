"""The foraging world: a 5x5 grid with three patches, one red, one blue and one empty.

Cells are the 21 open squares numbered row by row; both agents start in the centre. Actions are the
five moves in the order of the cells they lead to (up, left, stay, right, down), then eating. An agent
sees what a patch holds when it arrives, and chooses afterwards whether to eat.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations

import numpy as np
from numpy.typing import NDArray

RED, BLUE, EMPTY, NO_PATCH = 0, 1, 2, 3
"""What a cell holds. RED and BLUE are also the two things an agent can want."""

UP, LEFT, STAY, RIGHT, DOWN, EAT = range(6)
ACTIONS = 6

WATCH = ACTIONS
"""The seventh action, only with a view that watches (``watch``, ``near_watch``): stay, pay the
step and look at the expert."""

MAPS = np.array(list(permutations((RED, BLUE, EMPTY))))
"""MAPS[map, patch]: the six ways to fill the three patches."""

NO_CUE = len(MAPS)
"""The cue at every step but the first, when an agent sees no cue."""

_SIZE = 5
_BLOCKED = {(1, 1), (1, 3), (3, 1), (3, 3)}
_SQUARES = [(r, c) for r in range(_SIZE) for c in range(_SIZE) if (r, c) not in _BLOCKED]
_NUMBER = {square: cell for cell, square in enumerate(_SQUARES)}
CELLS = len(_SQUARES)
START = _NUMBER[(2, 2)]

Layout = tuple[int, int, int]
"""The cells of the three patches, nearest to the start first."""


def _moves() -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Destination and permission of each of the five moves from each cell, both [cell, move]."""
    offsets = ((-1, 0), (0, -1), (0, 0), (0, 1), (1, 0))
    to, open_ = np.empty((CELLS, 5), dtype=np.int64), np.empty((CELLS, 5), dtype=bool)
    for cell, (row, column) in enumerate(_SQUARES):
        for move, (down, right) in enumerate(offsets):
            target = _NUMBER.get((row + down, column + right))
            open_[cell, move] = target is not None
            to[cell, move] = cell if target is None else target
    return to, open_


MOVE_TO, CAN_MOVE = _moves()


def _distances() -> NDArray[np.int64]:
    """Steps between every pair of cells."""
    steps = np.full((CELLS, CELLS), -1, dtype=np.int64)
    for origin in range(CELLS):
        steps[origin, origin] = 0
        queue = deque([origin])
        while queue:
            cell = queue.popleft()
            for neighbour in MOVE_TO[cell]:
                if steps[origin, neighbour] < 0:
                    steps[origin, neighbour] = steps[origin, cell] + 1
                    queue.append(int(neighbour))
    return steps


DISTANCE = _distances()

_ROWS, _COLUMNS = np.array(_SQUARES).T
MANHATTAN = np.abs(_ROWS[:, None] - _ROWS) + np.abs(_COLUMNS[:, None] - _COLUMNS)
"""Manhattan distance between every pair of cells on the grid; blocked cells do not hide anything."""


@lru_cache(maxsize=None)
def layouts(*, all_checkable: bool = False) -> tuple[Layout, ...]:
    """Layouts with patches 2, 3 and 4 steps away and at least 2 steps apart (72 of them).

    By default only the 48 where walking to all three patches takes at least 9 steps, so that nobody
    can check every patch and still eat. ``all_checkable`` keeps all 72.
    """
    found = []
    for trio in combinations(range(CELLS), 3):
        patches = sorted(trio, key=lambda cell: int(DISTANCE[START, cell]))
        apart = min(DISTANCE[a, b] for a, b in combinations(patches, 2))
        if [int(DISTANCE[START, cell]) for cell in patches] != [2, 3, 4] or apart < 2:
            continue
        tour = min(
            DISTANCE[START, a] + DISTANCE[a, b] + DISTANCE[b, c]
            for a, b, c in permutations(patches)
        )
        if all_checkable or tour >= 9:
            found.append((patches[0], patches[1], patches[2]))
    return tuple(found)


def allowed(layout: Layout, cell: int) -> NDArray[np.bool_]:
    """Which of the six actions are possible in a cell: open moves, and eating on a patch."""
    return np.append(CAN_MOVE[cell], cell in layout)


def destination(cell: int, action: int) -> int:
    """The cell an action leads to from a cell. Eating leaves the agent where it is."""
    return cell if action == EAT else int(MOVE_TO[cell, action])


def toward(cell: int, target: int) -> NDArray[np.bool_]:
    """Which of the six actions are moves from a cell that lie on a shortest path to another."""
    closer = DISTANCE[MOVE_TO[cell], target] < DISTANCE[cell, target]
    return np.append(CAN_MOVE[cell] & closer, False)


VIEWS = ("all", "near", "watch", "near_watch")


@dataclass(frozen=True)
class View:
    """What a learner sees of the expert's moves.

    - ``all``: every move, wherever the learner stands (the paper's task).
    - ``near``: a move only when, after both have moved, the expert is at most ``radius`` steps away
      (Manhattan distance on the grid).
    - ``watch``: a move only in a step in which the learner takes ``WATCH``.
    - ``near_watch``: both: a move only when the learner takes ``WATCH`` and the expert is then at
      most ``radius`` steps away. Watching from too far shows nothing.

    A move that is seen shows the action and the cell it leads to. A move that is not seen shows
    nothing of the expert, its cell included.
    """

    kind: str = "all"
    radius: int = 2

    def __post_init__(self) -> None:
        if self.kind not in VIEWS:
            raise ValueError(f"unknown view {self.kind!r}; choose from {VIEWS}")
        if self.radius < 0:
            raise ValueError("the view radius cannot be negative")

    @property
    def limited(self) -> bool:
        return self.kind != "all"

    @property
    def watches(self) -> bool:
        """Does the learner have the ``WATCH`` action?"""
        return self.kind in ("watch", "near_watch")

    @property
    def by_distance(self) -> bool:
        """Does what it sees depend on how far the expert is?"""
        return self.kind in ("near", "near_watch")

    @property
    def actions(self) -> int:
        """How many actions the learner has: six, and ``WATCH`` with a view that watches."""
        return ACTIONS + self.watches

    def near(self, learner_cell: int) -> NDArray[np.bool_]:
        """[cell]: where the expert is within ``radius`` of a learner in this cell."""
        return np.asarray(MANHATTAN[learner_cell] <= self.radius)

    def sees(self, action: int, learner_cell: int, expert_cell: int) -> bool:
        """Is the expert's move seen, given the learner's action and both cells after the step?"""
        if self.watches and action != WATCH:
            return False
        return not self.by_distance or bool(self.near(learner_cell)[expert_cell])


@dataclass(frozen=True)
class World:
    """The truth of one episode. The loop and the evaluator read it; a learner never does."""

    layout: Layout
    contents: int  # the true map, an index into MAPS
    expert_cue: int | None  # the map the expert's cue shows; None for an expert without a cue
    expert_wants: int  # RED or BLUE
    learner_cue: int  # the map the learner starts out favouring


@dataclass(frozen=True)
class Observation:
    """What an agent sees after a step (or, before the first, its starting cue)."""

    cell: int
    patch: int  # RED, BLUE, EMPTY or NO_PATCH
    steps_left: int
    cue: int = NO_CUE
    expert_action: int | None = None  # None when nothing of the expert was seen
    finished: bool = False  # it has eaten the food it wants
    expert_cell: int | None = None  # where the seen move led; given only with a limited view


class ForagingEnv:
    """One agent foraging in one episode. The other agent's walk is given, because the expert ignores
    the learner. With a limited ``view`` the agent sees only some of the expert's moves."""

    def __init__(
        self,
        layout: Layout,
        contents: int,
        *,
        wants: int,
        cue: int,
        steps: int,
        view: View = View(),
    ) -> None:
        self.layout, self.contents, self.wants, self.cue = layout, contents, wants, cue
        self.steps, self.view = steps, view

    def reset(self) -> Observation:
        self.cell, self.taken, self.done = START, 0, False
        self.expert_cell = START
        return Observation(self.cell, NO_PATCH, self.steps, cue=self.cue)

    def step(self, action: int, expert_action: int | None = None) -> Observation:
        """Act once. An agent that has just eaten what it wants sees nothing more of the expert."""
        watching = action == WATCH and self.view.watches
        if self.done or not (
            watching or action < ACTIONS and allowed(self.layout, self.cell)[action]
        ):
            raise ValueError(f"action {action} is not possible in cell {self.cell}")
        self.taken += 1
        self.cell = self.cell if watching else destination(self.cell, action)
        finished = action == EAT and self._patch() == self.wants
        self.done = finished or self.taken == self.steps
        seen, expert_cell = expert_action, None
        if self.view.limited:
            if expert_action is None:
                raise ValueError("a limited view needs the expert's action at every step")
            self.expert_cell = destination(self.expert_cell, expert_action)
            if self.view.sees(action, self.cell, self.expert_cell):
                expert_cell = self.expert_cell
            else:
                seen = None
        return Observation(
            cell=self.cell,
            patch=self._patch(),
            steps_left=self.steps - self.taken,
            expert_action=None if finished else seen,
            finished=finished,
            expert_cell=None if finished else expert_cell,
        )

    def _patch(self) -> int:
        if self.cell not in self.layout:
            return NO_PATCH
        return int(MAPS[self.contents, self.layout.index(self.cell)])
