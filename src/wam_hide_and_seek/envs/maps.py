"""Random map generation.

A map is a ``(grid_size, grid_size)`` bool array where ``True`` marks a wall.
Every map has walls on its border and a single connected region of free cells:
pockets cut off by random walls are filled in, so agents can always reach each other.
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


def generate_map(cfg: EnvConfig, rng: np.random.Generator) -> np.ndarray:
    """Generate one map whose free cells are connected and cover enough of the board."""
    interior = (cfg.grid_size - 2) ** 2
    min_free = max(cfg.n_agents + cfg.n_boxes, int(np.ceil(cfg.min_free_ratio * interior)))
    for _ in range(cfg.map_max_retries):
        free = largest_component(~_random_walls(cfg, rng))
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
