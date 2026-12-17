"""Discrete actions and facing directions.

Coordinates are (y, x) = (row, column); y grows downward.
"""

from enum import IntEnum

import numpy as np


class Direction(IntEnum):
    """Facing direction of an agent."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


class Action(IntEnum):
    """What an agent does in one step. GRAB and LOCK only exist in games with boxes."""

    STAY = 0
    UP = 1
    RIGHT = 2
    DOWN = 3
    LEFT = 4
    GRAB = 5  # take hold of the faced box, or let go of the held one
    LOCK = 6  # lock or unlock the faced box (hiders only)


# Use ``EnvConfig.n_actions`` for the number that applies to a game.
N_ACTIONS = 5  # without boxes
N_BOX_ACTIONS = len(Action)

# (dy, dx) per Direction.
DIRECTION_DELTAS = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.int64)

# (dy, dx) per Action.
ACTION_DELTAS = np.zeros((len(Action), 2), dtype=np.int64)
ACTION_DELTAS[Action.UP : Action.LEFT + 1] = DIRECTION_DELTAS
