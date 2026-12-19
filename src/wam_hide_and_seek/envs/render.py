"""Draw hide-and-seek games as RGB frames and save them as videos.

Colours (Okabe-Ito, distinguishable with colour-vision deficiency): seekers are orange,
hiders blue. Floor cells are tinted with the colour of the team that sees them, the white
dot on an agent points where it faces, a yellow ring marks a hider that a seeker sees,
and a blind agent (a seeker during preparation) is greyed out. Boxes are green; a locked
one has a dark cross, and a held one a frame in the colour of its holder's team. The bar on
top shows the episode so far, one segment per step: grey = preparation, blue = hidden,
orange = found.
"""

from collections.abc import Sequence
from enum import IntEnum
from pathlib import Path

import numpy as np

from .actions import DIRECTION_DELTAS

FLOOR = np.array([245, 245, 245], dtype=np.float32)
GRID_LINE = np.array([222, 222, 222], dtype=np.float32)
WALL = np.array([64, 64, 64], dtype=np.float32)
SEEKER = np.array([213, 94, 0], dtype=np.float32)
HIDER = np.array([0, 114, 178], dtype=np.float32)
BOX = np.array([0, 158, 115], dtype=np.float32)
FOUND_RING = np.array([240, 228, 66], dtype=np.float32)
GREY = np.array([150, 150, 150], dtype=np.float32)
WHITE = np.array([255, 255, 255], dtype=np.float32)
EMPTY_BAR = np.array([230, 230, 230], dtype=np.float32)

BAR_HEIGHT = 16


class StepResult(IntEnum):
    """Outcome of one step, for the timeline bar."""

    PREP = 0
    HIDDEN = 1
    FOUND = 2


_BAR_COLORS = np.stack([GREY, HIDER, SEEKER])


def windows_to_board(windows: np.ndarray, pos: np.ndarray, size: int) -> np.ndarray:
    """Place each agent's egocentric window on the board.

    Args:
        windows: ``(A, S, S)`` array, window ``i`` centred on ``pos[i]``.
        pos: ``(A, 2)`` int positions ``(y, x)``.
        size: board side length.

    Returns:
        ``(A, size, size)`` array; cells outside a window are 0.
    """
    a, s, _ = windows.shape
    r = s // 2
    padded = np.zeros((a, size + 2 * r, size + 2 * r), dtype=windows.dtype)
    for i, (y, x) in enumerate(pos):
        padded[i, y : y + s, x : x + s] = windows[i]
    return padded[:, r : r + size, r : r + size]


def _disc(cell: int, cy: float, cx: float, radius: float) -> np.ndarray:
    """Anti-aliased coverage ``(cell, cell)`` of a disc; centre and radius in cells."""
    c = (np.arange(cell) + 0.5) / cell
    dist = np.hypot(c[:, None] - cy, c[None, :] - cx)
    return np.clip((radius - dist) * cell + 0.5, 0.0, 1.0)[..., None]


def _blend(base: np.ndarray, color: np.ndarray, alpha: np.ndarray | float) -> np.ndarray:
    return base * (1 - alpha) + color * alpha


def _box_tile(
    cell: int, shape: tuple[int, int], locked: bool, frame: np.ndarray | None
) -> np.ndarray:
    """Picture of a box of ``shape`` cells; ``frame`` is the colour of a thick border."""
    h, w = shape
    # Distance from the middle of the box, in cells.
    y = np.abs((np.arange(h * cell) + 0.5) / cell - h / 2)[:, None]
    x = np.abs((np.arange(w * cell) + 0.5) / cell - w / 2)[None, :]
    edge = np.maximum(y - (h - 1) / 2, x - (w - 1) / 2)[..., None]  # 0.5 on the border
    tile = np.where(edge > 0.44, WALL, BOX)
    if locked:
        cross = (np.abs(y - x) < 0.09) & (np.maximum(y, x) < 0.36)
        tile = np.where(cross[..., None], WALL, tile)
    if frame is not None:
        tile = np.where(edge > 0.33, frame, tile)
    return tile


def render_frame(
    walls: np.ndarray,
    pos: np.ndarray,
    facing: np.ndarray,
    is_seeker: np.ndarray,
    visible: np.ndarray,
    cell: int = 24,
    box_pos: np.ndarray | None = None,
    box_locked: np.ndarray | None = None,
    held: np.ndarray | None = None,
    box_shape: np.ndarray | None = None,
) -> np.ndarray:
    """Draw the board.

    Args:
        walls: ``(H, W)`` bool.
        pos: ``(A, 2)`` int positions ``(y, x)``.
        facing: ``(A,)`` int :class:`~.actions.Direction`.
        is_seeker: ``(A,)`` bool.
        visible: ``(A, S, S)`` cells each agent sees in its window (``obs["grid"]``
            channel ``visible``).
        cell: pixels per cell.
        box_pos: ``(K, 2)`` int top left cells of the boxes; None draws no boxes.
        box_locked: ``(K,)`` bool.
        held: ``(A,)`` int, index of the box each agent holds, -1 for none.
        box_shape: ``(K, 2)`` int heights and widths in cells; None if all are one cell.

    Returns:
        ``(H * cell, W * cell, 3)`` uint8 RGB image.
    """
    n = walls.shape[0]
    board = windows_to_board(visible.astype(bool), pos, n)  # (A, H, W)
    seen_by_seekers = board[is_seeker].any(axis=0)
    seen_by_hiders = board[~is_seeker].any(axis=0)

    cells = np.where(walls[..., None], WALL, FLOOR)
    floor = ~walls[..., None]
    cells = np.where(floor & seen_by_hiders[..., None], _blend(cells, HIDER, 0.18), cells)
    cells = np.where(floor & seen_by_seekers[..., None], _blend(cells, SEEKER, 0.28), cells)

    img = cells.repeat(cell, axis=0).repeat(cell, axis=1)
    if cell >= 8:
        lines = np.zeros((n * cell, n * cell, 1), dtype=bool)
        lines[::cell] = lines[:, ::cell] = True
        on_floor = floor.repeat(cell, axis=0).repeat(cell, axis=1)
        img = np.where(lines & on_floor, _blend(img, GRID_LINE, 0.6), img)

    if box_pos is not None:
        holder = {int(k): SEEKER if is_seeker[i] else HIDER for i, k in enumerate(held) if k >= 0}
        for k, (y, x) in enumerate(box_pos):
            h, w = (1, 1) if box_shape is None else box_shape[k]
            tile = _box_tile(cell, (h, w), bool(box_locked[k]), holder.get(k))
            img[y * cell : (y + h) * cell, x * cell : (x + w) * cell] = tile

    blind = ~visible.astype(bool).any(axis=(1, 2))
    for i, (y, x) in enumerate(pos):
        ys, xs = slice(y * cell, (y + 1) * cell), slice(x * cell, (x + 1) * cell)
        tile = img[ys, xs]
        if not is_seeker[i] and seen_by_seekers[y, x]:
            tile = _blend(tile, FOUND_RING, _disc(cell, 0.5, 0.5, 0.49))
        color = SEEKER if is_seeker[i] else HIDER
        if blind[i]:
            color = _blend(color, GREY, 0.6)
        tile = _blend(tile, color, _disc(cell, 0.5, 0.5, 0.38))
        dy, dx = DIRECTION_DELTAS[facing[i]]
        tile = _blend(tile, WHITE, _disc(cell, 0.5 + 0.2 * dy, 0.5 + 0.2 * dx, 0.11))
        img[ys, xs] = tile
    return np.rint(img).astype(np.uint8)


def render_timeline(history: Sequence[int], max_steps: int, width: int) -> np.ndarray:
    """Draw the :class:`StepResult` of each step so far as a ``(BAR_HEIGHT, width, 3)`` bar."""
    bar = np.tile(EMPTY_BAR, (BAR_HEIGHT, width, 1))
    edges = np.rint(np.linspace(0, width, max_steps + 1)).astype(int)
    for k, result in enumerate(history):
        bar[2:-2, edges[k] : edges[k + 1]] = _BAR_COLORS[int(result)]
    return np.rint(bar).astype(np.uint8)


def save_video(path: str | Path, frames: Sequence[np.ndarray], fps: int = 10) -> Path:
    """Save RGB frames as ``.mp4`` or ``.gif`` (chosen by the file extension)."""
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gif":
        imageio.mimsave(path, frames, duration=1000 / fps, loop=0)
    elif path.suffix == ".mp4":
        with imageio.get_writer(path, fps=fps, macro_block_size=2) as writer:
            for frame in frames:
                writer.append_data(frame)
    else:
        raise ValueError(f"unsupported video format {path.suffix!r}; use .mp4 or .gif")
    return path
