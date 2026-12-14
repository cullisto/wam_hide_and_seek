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
    """Movement action. Moving actions also set the facing direction."""

    STAY = 0
    UP = 1
    RIGHT = 2
    DOWN = 3
    LEFT = 4


N_ACTIONS = len(Action)

# (dy, dx) per Direction.
DIRECTION_DELTAS = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.int64)

# (dy, dx) per Action.
ACTION_DELTAS = np.concatenate([np.zeros((1, 2), dtype=np.int64), DIRECTION_DELTAS])
