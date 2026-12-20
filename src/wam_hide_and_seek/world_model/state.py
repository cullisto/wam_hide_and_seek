"""The full state of many games as tensors, and the observations that follow from it.

This is what the world model predicts and imagines with. It holds the same information as
``envs.vec_env.EnvState``, except that the box an agent holds is not stored by index: a held
box always stays in the cell its holder faces, so a flag is enough.
"""

from dataclasses import dataclass, fields

import numpy as np
import torch

from ..envs import EnvConfig, VecHideAndSeek
from ..envs.actions import DIRECTION_DELTAS


@dataclass
class BoardState:
    """``B`` games with ``A`` agents (seekers first) and ``K`` boxes."""

    walls: torch.Tensor  # (B, H, W) bool
    pos: torch.Tensor  # (B, A, 2) int64, (y, x)
    facing: torch.Tensor  # (B, A) int64, Direction
    holding: torch.Tensor  # (B, A) bool
    box_pos: torch.Tensor  # (B, K, 2) int64
    box_locked: torch.Tensor  # (B, K) bool
    t: torch.Tensor  # (B,) int64, steps taken in the episode

    @classmethod
    def from_env(cls, env: VecHideAndSeek, device: torch.device | str = "cpu") -> BoardState:
        """Copy the current state of a real environment."""
        s = env.state
        if s is None:
            raise RuntimeError("call env.reset() first")
        arrays = (s.walls, s.pos, s.facing, s.held >= 0, s.box_pos, s.box_locked, s.t)
        return cls(*(torch.from_numpy(np.array(a)).to(device) for a in arrays))

    def __getitem__(self, idx) -> BoardState:
        return BoardState(*(getattr(self, f.name)[idx] for f in fields(self)))


def check_supported(cfg: EnvConfig) -> None:
    """The world model only knows boxes that cover a single cell."""
    if cfg.n_boxes < 1 or cfg.n_long_boxes:
        raise ValueError("the world model needs games with boxes, all of them one cell wide")


def put(shape: tuple[int, int, int], cells: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """``(B, H, W)`` bool planes that are True at the ``cells`` ``(B, N, 2)`` with ``values``."""
    b, h, w = shape
    plane = torch.zeros(b, h * w, dtype=torch.uint8, device=cells.device)
    index = cells[..., 0] * w + cells[..., 1]
    plane.scatter_reduce_(1, index, values.to(torch.uint8), reduce="amax")
    return plane.view(b, h, w).bool()


def windows(planes: torch.Tensor, pos: torch.Tensor, radius: int, fill: bool) -> torch.Tensor:
    """Cut the window around each agent out of ``(B, P, H, W)`` bool planes.

    Returns ``(B, A, P, S, S)``; cells outside the board are ``fill``.
    """
    b, p = planes.shape[:2]
    padded = torch.nn.functional.pad(planes, (radius,) * 4, value=fill)
    width, s = padded.shape[-1], 2 * radius + 1
    span = torch.arange(s, device=pos.device)
    offsets = (span[:, None] * width + span).flatten()  # (S * S,), from the top left corner
    index = (pos[..., 0] * width + pos[..., 1])[..., None] + offsets  # (B, A, S * S)
    a = pos.shape[1]
    index = index.view(b, 1, a * s * s).expand(b, p, -1)
    out = padded.flatten(2).gather(2, index)
    return out.view(b, p, a, s, s).transpose(1, 2)


def blocking_windows(state: BoardState, radius: int) -> torch.Tensor:
    """Cells that block sight (walls, boxes, outside) around each agent, ``(B, A, S, S)``."""
    boxes = put(state.walls.shape, state.box_pos, torch.ones_like(state.box_locked))
    return windows((state.walls | boxes)[:, None], state.pos, radius, fill=True)[:, :, 0]


def blind(state: BoardState, cfg: EnvConfig) -> torch.Tensor:
    """``(B, A)`` bool, the seekers during the preparation phase."""
    seeker = torch.arange(cfg.n_agents, device=state.t.device) < cfg.n_seekers
    return (state.t < cfg.prep_steps)[:, None] & seeker


def observe(
    state: BoardState, visible: torch.Tensor, cfg: EnvConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Observations of all agents, given the cells each of them sees.

    Args:
        state: the games.
        visible: ``(B, A, S, S)`` bool.
        cfg: environment settings.

    Returns:
        ``(grid, vector, found)``: ``grid`` ``(B, A, 7, S, S)`` uint8 and ``vector``
        ``(B, A, 8)`` float32 as in :class:`VecHideAndSeek`, and ``found`` ``(B,)`` bool, some
        seeker sees some hider.
    """
    shape, r, n_seekers = state.walls.shape, cfg.view_radius, cfg.n_seekers
    seeker = torch.arange(cfg.n_agents, device=visible.device) < n_seekers
    there = torch.ones_like(state.holding)
    planes = torch.stack(
        [
            put(shape, state.pos, there & seeker),
            put(shape, state.pos, there & ~seeker),
            put(shape, state.box_pos, torch.ones_like(state.box_locked)),
            put(shape, state.box_pos, state.box_locked),
        ],
        dim=1,
    )
    seen = windows(planes, state.pos, r, False) & visible[:, :, None]
    seekers, hiders, boxes, locked = seen.unbind(2)
    board = torch.ones_like(state.walls)[:, None]
    outside = ~windows(board, state.pos, r, False)[:, :, 0] & ~blind(state, cfg)[..., None, None]
    walls = windows(state.walls[:, None], state.pos, r, True)[:, :, 0] & visible & ~boxes

    is_seeker = seeker[None, :, None, None]
    mates = torch.where(is_seeker, seekers, hiders)
    mates[..., r, r] = False  # the agent itself
    opponents = torch.where(is_seeker, hiders, seekers)
    grid = torch.stack([visible, walls, outside, mates, opponents, boxes, locked], dim=2)

    b, a = state.facing.shape
    vector = torch.zeros(b, a, 8, device=visible.device)
    vector[..., 0] = (state.t < cfg.prep_steps)[:, None]
    vector[..., 1] = (1.0 - state.t.double() / cfg.max_steps)[:, None]
    vector[..., 2:6] = torch.nn.functional.one_hot(state.facing, 4).float()
    vector[..., 6] = seeker.float()
    vector[..., 7] = state.holding.float()
    found = opponents[:, :n_seekers].flatten(1).any(dim=1)
    return grid.to(torch.uint8), vector, found


def front_cells(state: BoardState) -> torch.Tensor:
    """The cell each agent faces, ``(B, A, 2)``."""
    return state.pos + torch.as_tensor(DIRECTION_DELTAS, device=state.pos.device)[state.facing]
