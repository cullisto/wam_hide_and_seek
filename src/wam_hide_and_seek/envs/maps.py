"""Random map generation.

A map is a ``(grid_size, grid_size)`` bool array where ``True`` marks a wall.
Every map has walls on its border and a single connected region of free cells, so agents
can always reach each other. Walls are either random segments, where the pockets they cut off
are filled in, or split the board into rooms joined by doors (``EnvConfig.n_rooms``).
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .actions import DIRECTION_DELTAS
from .config import EnvConfig


def largest_component(free: np.ndarray) -> np.ndarray:
    """Return a mask of the largest 4-connected component of ``free`` cells."""
    h, w = free.shape
    labels = np.full((h, w), -1, dtype=np.int64)
    sizes: list[int] = []
    for sy, sx in zip(*np.nonzero(free), strict=True):
        if labels[sy, sx] >= 0:
            continue
        label = len(sizes)
        labels[sy, sx] = label
        queue = deque([(sy, sx)])
        size = 0
        while queue:
            y, x = queue.popleft()
            size += 1
            for dy, dx in DIRECTION_DELTAS:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and free[ny, nx] and labels[ny, nx] < 0:
                    labels[ny, nx] = label
                    queue.append((ny, nx))
        sizes.append(size)
    if not sizes:
        return np.zeros_like(free)
    return labels == int(np.argmax(sizes))


def is_connected(free: np.ndarray) -> bool:
    """Whether all ``free`` cells form one 4-connected component."""
    return bool(free.any()) and int(largest_component(free).sum()) == int(free.sum())


def _random_walls(cfg: EnvConfig, rng: np.random.Generator) -> np.ndarray:
    n = cfg.grid_size
    walls = np.zeros((n, n), dtype=bool)
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True

    for _ in range(rng.integers(cfg.n_wall_segments[0], cfg.n_wall_segments[1] + 1)):
        length = int(rng.integers(cfg.wall_segment_length[0], cfg.wall_segment_length[1] + 1))
        y, x = (int(v) for v in rng.integers(1, n - 1, size=2))
        if rng.random() < 0.5:
            walls[y, x : min(x + length, n - 1)] = True
        else:
            walls[y : min(y + length, n - 1), x] = True

    n_obstacles = int(rng.integers(cfg.n_obstacles[0], cfg.n_obstacles[1] + 1))
    ys = rng.integers(1, n - 1, size=n_obstacles)
    xs = rng.integers(1, n - 1, size=n_obstacles)
    walls[ys, xs] = True
    return walls


def _room_walls(cfg: EnvConfig, rng: np.random.Generator) -> np.ndarray:
    """Rooms made by splitting the board again and again with walls that have one door each.

    There are fewer rooms than drawn from ``cfg.n_rooms`` when none of them can be split.
    """
    n, small = cfg.grid_size, cfg.min_room_size
    walls = np.zeros((n, n), dtype=bool)
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True

    rooms = [(slice(1, n - 1), slice(1, n - 1))]  # (rows, columns) of each room
    for _ in range(rng.integers(cfg.n_rooms[0], cfg.n_rooms[1] + 1) - 1):
        splits = []
        for i, (ys, xs) in enumerate(rooms):
            # A new wall must not end at a door, which it would block.
            for y in range(ys.start + small, ys.stop - small):
                if walls[y, xs.start - 1] and walls[y, xs.stop]:
                    splits.append(
                        (i, (y, xs), (slice(ys.start, y), xs), (slice(y + 1, ys.stop), xs))
                    )
            for x in range(xs.start + small, xs.stop - small):
                if walls[ys.start - 1, x] and walls[ys.stop, x]:
                    splits.append(
                        (i, (ys, x), (ys, slice(xs.start, x)), (ys, slice(x + 1, xs.stop)))
                    )
        if not splits:
            break
        i, wall, *halves = splits[rng.integers(len(splits))]
        walls[wall] = True
        line = walls[wall]  # a view of the new wall
        line[rng.integers(len(line))] = False
        rooms[i : i + 1] = halves

    for _ in range(rng.integers(cfg.n_obstacles[0], cfg.n_obstacles[1] + 1)):
        y, x = rng.integers(1, n - 1, size=2)
        if not walls[y, x]:
            walls[y, x] = True
            if not is_connected(~walls):  # it blocks a door or cuts off a corner
                walls[y, x] = False
    return walls


def generate_map(cfg: EnvConfig, rng: np.random.Generator) -> np.ndarray:
    """Generate one map whose free cells are connected and cover enough of the board."""
    make_walls = _random_walls if cfg.n_rooms is None else _room_walls
    interior = (cfg.grid_size - 2) ** 2
    min_free = max(cfg.n_agents + cfg.n_box_cells, int(np.ceil(cfg.min_free_ratio * interior)))
    for _ in range(cfg.map_max_retries):
        free = largest_component(~make_walls(cfg, rng))
        if int(free.sum()) >= min_free:
            return ~free
    raise RuntimeError(
        f"could not generate a map with >= {min_free} free cells in "
        f"{cfg.map_max_retries} tries; lower the wall density or min_free_ratio"
    )


@dataclass(frozen=True)
class MapPool:
    """A fixed set of pre-generated maps, sampled per episode.

    Use different seeds for training and evaluation pools to test generalization
    to unseen maps.
    """

    walls: np.ndarray  # (n_maps, grid_size, grid_size) bool

    @classmethod
    def generate(cls, cfg: EnvConfig, n_maps: int, seed: int) -> MapPool:
        if n_maps < 1:
            raise ValueError(f"n_maps must be >= 1, got {n_maps}")
        rng = np.random.default_rng(seed)
        walls = np.stack([generate_map(cfg, rng) for _ in range(n_maps)])
        walls.setflags(write=False)
        return cls(walls=walls)

    def __len__(self) -> int:
        return self.walls.shape[0]

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Draw ``size`` map indices uniformly with replacement."""
        return rng.integers(0, len(self), size=size)


def format_map(walls: np.ndarray, marks: dict[tuple[int, int], str] | None = None) -> str:
    """Render a map as text (``#`` wall, ``.`` free), optionally marking cells."""
    rows = [["#" if cell else "." for cell in row] for row in walls]
    for (y, x), char in (marks or {}).items():
        rows[y][x] = char
    return "\n".join("".join(row) for row in rows)
