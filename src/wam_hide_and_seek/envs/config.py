"""Environment configuration."""

from dataclasses import dataclass

from .actions import N_ACTIONS, N_BOX_ACTIONS


@dataclass(frozen=True)
class EnvConfig:
    """Settings of the 2D grid hide-and-seek environment.

    The board is ``grid_size`` x ``grid_size`` with walls on the border, so agents
    move in the ``(grid_size - 2)`` x ``(grid_size - 2)`` interior.
    """

    grid_size: int = 16
    n_seekers: int = 1
    n_hiders: int = 1
    # With a number, the agents of a team start at most this many steps (walking around walls)
    # from the first one of the team. With None every agent starts anywhere.
    team_start_distance: int | None = None
    # Boxes that agents can move and hiders can lock. With 0 the game has neither the box
    # actions nor the box observations.
    n_boxes: int = 0
    # How many of the boxes are ``long_box_length`` cells long and one cell wide. Each lies
    # along a row or a column, drawn at random for every episode, and never turns.
    n_long_boxes: int = 0
    long_box_length: int = 3

    # Episode timing. The seeker cannot move or see during the first ``prep_steps``.
    max_steps: int = 80
    prep_steps: int = 20

    # Vision: Euclidean radius in cells, blocked by walls and boxes.
    # ``view_angle`` < 360 restricts vision to a cone around the facing direction.
    view_radius: int = 5
    view_angle: float = 360.0

    # Map generation (all ranges are inclusive). By default walls are random segments. With
    # ``n_rooms`` they split the board into that many rooms joined by doors one cell wide,
    # each room at least ``min_room_size`` cells in both directions.
    n_rooms: tuple[int, int] | None = None
    min_room_size: int = 3
    n_wall_segments: tuple[int, int] = (3, 6)
    wall_segment_length: tuple[int, int] = (3, 8)
    n_obstacles: tuple[int, int] = (4, 10)
    # Minimum share of interior cells that must stay reachable.
    min_free_ratio: float = 0.6
    map_max_retries: int = 100

    def __post_init__(self) -> None:
        if self.grid_size < 5:
            raise ValueError(f"grid_size must be >= 5, got {self.grid_size}")
        if self.n_seekers < 1 or self.n_hiders < 1:
            raise ValueError("n_seekers and n_hiders must be >= 1")
        if self.team_start_distance is not None and self.team_start_distance < 1:
            raise ValueError(f"team_start_distance must be >= 1, got {self.team_start_distance}")
        if self.n_boxes < 0:
            raise ValueError(f"n_boxes must be >= 0, got {self.n_boxes}")
        if not 0 <= self.n_long_boxes <= self.n_boxes:
            raise ValueError(
                f"n_long_boxes must be in [0, n_boxes], got {self.n_long_boxes} "
                f"with n_boxes={self.n_boxes}"
            )
        if not 2 <= self.long_box_length <= self.grid_size - 2:
            raise ValueError(
                f"long_box_length must be in [2, grid_size - 2], got {self.long_box_length}"
            )
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if not 0 <= self.prep_steps < self.max_steps:
            raise ValueError(
                f"prep_steps must be in [0, max_steps), got {self.prep_steps} "
                f"with max_steps={self.max_steps}"
            )
        if self.view_radius < 1:
            raise ValueError(f"view_radius must be >= 1, got {self.view_radius}")
        if not 0 < self.view_angle <= 360:
            raise ValueError(f"view_angle must be in (0, 360], got {self.view_angle}")
        for name in ("n_wall_segments", "wall_segment_length", "n_obstacles"):
            lo, hi = getattr(self, name)
            if not 0 <= lo <= hi:
                raise ValueError(f"{name} must satisfy 0 <= lo <= hi, got {(lo, hi)}")
        if self.wall_segment_length[0] < 1:
            raise ValueError("wall_segment_length must be >= 1")
        if self.n_rooms is not None and not 1 <= self.n_rooms[0] <= self.n_rooms[1]:
            raise ValueError(f"n_rooms must satisfy 1 <= lo <= hi, got {self.n_rooms}")
        if self.min_room_size < 1:
            raise ValueError(f"min_room_size must be >= 1, got {self.min_room_size}")
        if not 0 < self.min_free_ratio <= 1:
            raise ValueError(f"min_free_ratio must be in (0, 1], got {self.min_free_ratio}")
        if self.map_max_retries < 1:
            raise ValueError(f"map_max_retries must be >= 1, got {self.map_max_retries}")

    @property
    def n_agents(self) -> int:
        return self.n_seekers + self.n_hiders

    @property
    def n_box_cells(self) -> int:
        """Number of cells all boxes cover together."""
        return self.n_boxes + self.n_long_boxes * (self.long_box_length - 1)

    @property
    def n_actions(self) -> int:
        """Number of actions agents choose from (see :class:`~.actions.Action`)."""
        return N_BOX_ACTIONS if self.n_boxes else N_ACTIONS

    @property
    def window_size(self) -> int:
        """Side length of the egocentric observation window."""
        return 2 * self.view_radius + 1
