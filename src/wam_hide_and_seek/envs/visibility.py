"""Line of sight and field of view on the grid.

Cells are unit squares centred on integer coordinates. An observer sees a target
cell when the segment between the two cell centres is not blocked:

* every cell whose interior the segment crosses must be non-blocking, and
* where the segment passes exactly through a cell corner, at least one of the two
  cells beside that corner must be non-blocking (vision squeezes through a diagonal
  gap only if one side is open).

This rule is symmetric: A sees B through walls exactly when B sees A. A blocking cell
is itself visible; what lies behind it is not. Agents never block vision.

For every offset inside the ``(2r + 1)`` x ``(2r + 1)`` window the cells to check are
computed once (:func:`build_ray_table`), independent of the map. At run time each
agent's window of blocking cells is cut out and all rays are checked with one matrix
product over the batch, so blocking cells may move (boxes).
"""

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .actions import DIRECTION_DELTAS


def segment_cells(dy: int, dx: int) -> tuple[list[tuple[int, int]], list[tuple[tuple, tuple]]]:
    """Cells between ``(0, 0)`` and ``(dy, dx)`` that can block the line of sight.

    Returns ``(cells, corner_pairs)``: ``cells`` whose interior the segment crosses
    (excluding both end cells), and pairs of cells beside each corner the segment
    passes through exactly.
    """
    if dy == 0 and dx == 0:
        return [], []

    def crossings(d: int) -> set[Fraction]:
        # Parameter t in (0, 1) where the coordinate crosses a cell boundary m + 1/2.
        return {Fraction(2 * m + 1, 2 * d) for m in range(min(0, d), max(0, d))}

    ty, tx = crossings(dy), crossings(dx)
    ts = [Fraction(0), *sorted(ty | tx), Fraction(1)]

    def cell_at(t: Fraction) -> tuple[int, int]:
        return round(t * dy), round(t * dx)

    path = [cell_at((a + b) / 2) for a, b in zip(ts, ts[1:], strict=False)]
    cells = [c for c in path if c not in ((0, 0), (dy, dx))]

    corner_pairs = []
    for i, t in enumerate(ts[1:-1]):
        if t in ty and t in tx:
            (y0, x0), (y1, x1) = path[i], path[i + 1]
            corner_pairs.append(((y0, x1), (y1, x0)))
    return cells, corner_pairs


@dataclass(frozen=True)
class RayTable:
    """Precomputed line-of-sight checks for every cell of the view window.

    Window cells are numbered ``(dy + r) * S + (dx + r)`` for the offset ``(dy, dx)``.
    The ray to a cell is blocked when one of its single cells blocks, or when both
    cells of one of its corner pairs block. ``pair_a`` / ``pair_b`` list the distinct
    corner pairs, and ``incidence[c, m]`` is 1 when feature ``c`` lies on the ray to
    cell ``m``; features are the ``S * S`` window cells followed by the corner pairs.
    The number of blocking features on every ray is then one matrix product.
    """

    radius: int
    view_angle: float
    pair_a: np.ndarray  # (P,) int, window cell index
    pair_b: np.ndarray  # (P,) int
    incidence: np.ndarray  # (S * S + P, S * S) float32
    in_range: np.ndarray  # (S, S) bool: within the Euclidean view radius
    cone: np.ndarray  # (4, S, S) bool: within the view angle, per facing Direction

    @property
    def size(self) -> int:
        return 2 * self.radius + 1


@lru_cache(maxsize=16)
def build_ray_table(radius: int, view_angle: float = 360.0) -> RayTable:
    """Build the :class:`RayTable` for a view radius and angle (in degrees)."""
    s = 2 * radius + 1

    def index(dy: int, dx: int) -> int:
        return (dy + radius) * s + (dx + radius)

    rays = {}
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            cells, pairs = segment_cells(dy, dx)
            pairs = [tuple(sorted((index(*a), index(*b)))) for a, b in pairs]
            rays[index(dy, dx)] = ([index(*c) for c in cells], pairs)

    corner_pairs = sorted({p for _, pairs in rays.values() for p in pairs})
    pair_id = {p: s * s + i for i, p in enumerate(corner_pairs)}
    incidence = np.zeros((s * s + len(corner_pairs), s * s), dtype=np.float32)
    for m, (cells, pairs) in rays.items():
        incidence[cells, m] = 1.0
        incidence[[pair_id[p] for p in pairs], m] = 1.0
    pair_a = np.array([a for a, _ in corner_pairs], dtype=np.int64)
    pair_b = np.array([b for _, b in corner_pairs], dtype=np.int64)

    span = np.arange(-radius, radius + 1)
    dys, dxs = np.meshgrid(span, span, indexing="ij")
    in_range = dys**2 + dxs**2 <= radius**2

    if view_angle >= 360:
        cone = np.ones((4, s, s), dtype=bool)
    else:
        norm = np.hypot(dys, dxs)
        cos_half = math.cos(math.radians(view_angle / 2))
        cone = np.empty((4, s, s), dtype=bool)
        for d, (fy, fx) in enumerate(DIRECTION_DELTAS):
            with np.errstate(invalid="ignore", divide="ignore"):
                cos = (dys * fy + dxs * fx) / norm
            cone[d] = (norm == 0) | (cos >= cos_half - 1e-9)

    for arr in (pair_a, pair_b, incidence, in_range, cone):
        arr.setflags(write=False)
    return RayTable(radius, view_angle, pair_a, pair_b, incidence, in_range, cone)


def extract_windows(grid: np.ndarray, pos: np.ndarray, radius: int, fill: bool) -> np.ndarray:
    """Cut the ``(2r + 1)`` x ``(2r + 1)`` window around each agent out of a per-env grid.

    Args:
        grid: ``(B, H, W)`` array.
        pos: ``(B, A, 2)`` int, window centres ``(y, x)``.
        radius: window radius ``r``.
        fill: value for cells outside the board.

    Returns:
        ``(B, A, S, S)``; index ``(r + dy, r + dx)`` is the cell at offset ``(dy, dx)``.
    """
    r = radius
    padded = np.pad(grid, ((0, 0), (r, r), (r, r)), constant_values=fill)
    b, hp, wp = padded.shape
    span = np.arange(2 * r + 1)
    offsets = span[:, None] * wp + span[None, :]  # (S, S), from the window's top-left
    # After padding by r, the window's top-left corner sits at the agent's original (y, x).
    top_left = np.arange(b)[:, None] * (hp * wp) + pos[..., 0] * wp + pos[..., 1]  # (B, A)
    return padded.ravel().take(top_left[:, :, None, None] + offsets)


def visible_from_windows(
    blocking_windows: np.ndarray, facing: np.ndarray, table: RayTable
) -> np.ndarray:
    """Visible cells given each agent's window of blocking cells.

    Args:
        blocking_windows: ``(B, A, S, S)`` bool from :func:`extract_windows`, with
            cells outside the board marked as blocking.
        facing: ``(B, A)`` int, :class:`~.actions.Direction` of each agent.
        table: ray table from :func:`build_ray_table`.

    Returns:
        ``(B, A, S, S)`` bool.
    """
    b, a, s, _ = blocking_windows.shape
    flat = blocking_windows.reshape(b * a, s * s)
    pairs = flat[:, table.pair_a] & flat[:, table.pair_b]
    features = np.concatenate([flat, pairs], axis=1).astype(np.float32)
    blocked = (features @ table.incidence).reshape(b, a, s, s) > 0
    return ~blocked & table.in_range & table.cone[facing]


def visible_window(
    blocking: np.ndarray, pos: np.ndarray, facing: np.ndarray, table: RayTable
) -> np.ndarray:
    """Cells each agent sees in its egocentric window.

    Args:
        blocking: ``(B, H, W)`` bool, cells that block vision.
        pos: ``(B, A, 2)`` int, agent positions ``(y, x)`` on non-blocking cells.
        facing: ``(B, A)`` int, :class:`~.actions.Direction` of each agent.
        table: ray table from :func:`build_ray_table`.

    Returns:
        ``(B, A, S, S)`` bool; index ``(r + dy, r + dx)`` is the cell at offset
        ``(dy, dx)`` from the agent.
    """
    windows = extract_windows(blocking, pos, table.radius, fill=True)
    return visible_from_windows(windows, facing, table)


def lookup_offsets(windows: np.ndarray, src: np.ndarray, dst: np.ndarray, radius: int):
    """Look up, in each source agent's window, the cell where each target stands.

    Args:
        windows: ``(B, Ao, S, S)`` per-source windows.
        src: ``(B, Ao, 2)`` int source positions.
        dst: ``(B, At, 2)`` int target positions.
        radius: window radius ``r``.

    Returns:
        ``(values, in_window, iy, ix)``, each ``(B, Ao, At)``: the window value at the
        target (meaningless where ``in_window`` is False) and its window index.
    """
    delta = dst[:, None, :, :] - src[:, :, None, :]  # (B, Ao, At, 2)
    in_window = (np.abs(delta) <= radius).all(axis=-1)
    iy = np.clip(delta[..., 0] + radius, 0, 2 * radius)
    ix = np.clip(delta[..., 1] + radius, 0, 2 * radius)
    bi = np.arange(windows.shape[0])[:, None, None]
    ai = np.arange(windows.shape[1])[None, :, None]
    return windows[bi, ai, iy, ix], in_window, iy, ix


def can_see(
    blocking: np.ndarray,
    observer_pos: np.ndarray,
    observer_facing: np.ndarray,
    target_pos: np.ndarray,
    table: RayTable,
) -> np.ndarray:
    """Whether each observer sees each target cell.

    Args:
        blocking: ``(B, H, W)`` bool.
        observer_pos: ``(B, Ao, 2)`` int.
        observer_facing: ``(B, Ao)`` int Direction.
        target_pos: ``(B, At, 2)`` int.
        table: ray table from :func:`build_ray_table`.

    Returns:
        ``(B, Ao, At)`` bool.
    """
    vis = visible_window(blocking, observer_pos, observer_facing, table)
    seen, in_window, _, _ = lookup_offsets(vis, observer_pos, target_pos, table.radius)
    return seen & in_window
