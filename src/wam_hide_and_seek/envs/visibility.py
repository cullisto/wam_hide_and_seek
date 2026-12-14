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
computed once (:func:`build_ray_table`), independent of the map, so the check is a
gather + ``any`` over a batch and works for blocking cells that move (boxes).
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
    """Precomputed line-of-sight checks for every offset of the view window.

    The offset ``(dy, dx)`` is stored at index ``(dy + r, dx + r)``. It is blocked
    when, for some ``k``, both ``(a_dy, a_dx)[..., k]`` and ``(b_dy, b_dx)[..., k]``
    (relative to the observer) are blocking. A single cell is stored with ``a == b``;
    unused slots point at the observer's own cell, which is never blocking.
    """

    radius: int
    view_angle: float
    a_dy: np.ndarray  # (S, S, K) int
    a_dx: np.ndarray
    b_dy: np.ndarray
    b_dx: np.ndarray
    in_range: np.ndarray  # (S, S) bool: within the Euclidean view radius
    cone: np.ndarray  # (4, S, S) bool: within the view angle, per facing Direction

    @property
    def size(self) -> int:
        return 2 * self.radius + 1


@lru_cache(maxsize=16)
def build_ray_table(radius: int, view_angle: float = 360.0) -> RayTable:
    """Build the :class:`RayTable` for a view radius and angle (in degrees)."""
    s = 2 * radius + 1
    offsets = range(-radius, radius + 1)
    checks = {
        (dy, dx): [(c, c) for c in cells] + pairs
        for dy in offsets
        for dx in offsets
        for cells, pairs in [segment_cells(dy, dx)]
    }
    k = max(1, max(len(v) for v in checks.values()))

    table = np.zeros((4, s, s, k), dtype=np.int64)  # a_dy, a_dx, b_dy, b_dx
    for (dy, dx), pairs in checks.items():
        for j, ((ay, ax), (by, bx)) in enumerate(pairs):
            table[:, dy + radius, dx + radius, j] = (ay, ax, by, bx)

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

    for arr in (table, in_range, cone):
        arr.setflags(write=False)
    return RayTable(radius, view_angle, *table, in_range=in_range, cone=cone)


class _FlatGrid:
    """Blocking cells padded by the view radius and flattened, for fast 1-D gathers.

    Cells outside the board block vision, so windows never index out of range.
    """

    def __init__(self, blocking: np.ndarray, table: RayTable) -> None:
        r = table.radius
        padded = np.pad(blocking, ((0, 0), (r, r), (r, r)), constant_values=True)
        _, hp, wp = padded.shape
        self.flat = padded.ravel()
        self.row = wp
        self.cell = hp * wp
        self.radius = r
        # Ray checks as flat offsets relative to the observer: (S, S, K).
        self.a_off = table.a_dy * wp + table.a_dx
        self.b_off = table.b_dy * wp + table.b_dx

    def base(self, pos: np.ndarray) -> np.ndarray:
        """Flat index of each position; ``pos`` is ``(B, ..., 2)``."""
        batch = np.arange(pos.shape[0]).reshape((-1,) + (1,) * (pos.ndim - 2))
        y, x = pos[..., 0] + self.radius, pos[..., 1] + self.radius
        return batch * self.cell + y * self.row + x

    def blocked(self, base: np.ndarray, a_off: np.ndarray, b_off: np.ndarray) -> np.ndarray:
        """Whether rays are blocked; offsets broadcast against ``base`` with a trailing K axis."""
        a = self.flat.take(base + a_off)
        b = self.flat.take(base + b_off)
        return (a & b).any(axis=-1)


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
    s = table.size
    grid = _FlatGrid(blocking, table)
    # Only cells within the radius can be visible, so only those rays are traced.
    iy, ix = np.nonzero(table.in_range)
    base = grid.base(pos)[:, :, None, None]  # (B, A, 1, 1)
    open_ = ~grid.blocked(base, grid.a_off[iy, ix], grid.b_off[iy, ix])  # (B, A, M)

    vis = np.zeros(pos.shape[:2] + (s, s), dtype=bool)
    vis[:, :, iy, ix] = open_
    return vis & table.cone[facing]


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
    r, s = table.radius, table.size
    delta = target_pos[:, None, :, :] - observer_pos[:, :, None, :]  # (B, Ao, At, 2)
    in_window = (np.abs(delta) <= r).all(axis=-1)
    iy = np.clip(delta[..., 0] + r, 0, s - 1)
    ix = np.clip(delta[..., 1] + r, 0, s - 1)

    grid = _FlatGrid(blocking, table)
    base = grid.base(observer_pos)[:, :, None, None]  # (B, Ao, 1, 1)
    blocked = grid.blocked(base, grid.a_off[iy, ix], grid.b_off[iy, ix])  # (B, Ao, At)

    facing = observer_facing[:, :, None]
    return in_window & table.in_range[iy, ix] & table.cone[facing, iy, ix] & ~blocked
