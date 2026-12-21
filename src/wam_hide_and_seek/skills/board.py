"""Compact preparation trajectories and full-board observations."""

from dataclasses import dataclass

import numpy as np
import torch

from ..envs import EnvConfig

BOARD_CHANNELS = ("wall", "me", "teammate", "opponent", "box", "locked_box", "held_by_me")
BOARD_VECTOR = (
    "facing_up",
    "facing_right",
    "facing_down",
    "facing_left",
    "holding",
    "prep_progress",
)
STATE_FIELDS = ("pos", "facing", "box_pos", "box_locked", "held")


@dataclass
class PrepEpisodes:
    """E episodes with T actions and T + 1 states, including the final board."""

    walls: np.ndarray  # (E, N, N) bool
    pos: np.ndarray  # (E, T + 1, A, 2) int8
    facing: np.ndarray  # (E, T + 1, A) int8
    box_pos: np.ndarray  # (E, T + 1, K, 2) int8
    box_shape: np.ndarray  # (E, K, 2) int8
    box_locked: np.ndarray  # (E, T + 1, K) bool
    held: np.ndarray  # (E, T + 1, A) int8
    actions: np.ndarray  # (E, T, A) int8
    source: np.ndarray  # (E,) int8
    n_seekers: int | None = None

    def __post_init__(self):
        if self.n_seekers is None:
            self.n_seekers = self.actions.shape[-1] // 2

    def arrays(self):
        return {k: v for k, v in vars(self).items() if k != "n_seekers"}

    def select(self, index):
        """Select whole episodes."""
        return PrepEpisodes(
            **{k: v[index] for k, v in self.arrays().items()}, n_seekers=self.n_seekers
        )

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path) as archive:
            data = dict(archive)
        if "n_seekers" in data:
            data["n_seekers"] = int(data["n_seekers"])
        return cls(**data)

    @classmethod
    def concatenate(cls, episodes):
        if not episodes or any(e.n_seekers != episodes[0].n_seekers for e in episodes):
            raise ValueError("Expected episodes with the same team sizes")
        return cls(
            **{k: np.concatenate([getattr(e, k) for e in episodes]) for k in episodes[0].arrays()},
            n_seekers=episodes[0].n_seekers,
        )

    def config(self):
        """Recover the geometry and timing needed for rendering."""
        _, steps, agents = self.actions.shape
        lengths = self.box_shape[0].max(axis=-1)
        return EnvConfig(
            grid_size=self.walls.shape[-1],
            n_seekers=self.n_seekers,
            n_hiders=agents - self.n_seekers,
            prep_steps=steps,
            max_steps=steps + 1,
            n_boxes=len(lengths),
            n_long_boxes=int((lengths > 1).sum()),
            long_box_length=int(lengths.max(initial=2)),
        )


def render(cfg, walls, pos, facing, box_pos, box_shape, box_locked, held, t, agent):
    """Render one agent per board as (B, C, N, N) and (B, 6) float32."""
    device = walls.device
    b, n, _ = walls.shape
    rows = torch.arange(b, device=device)
    agent = agent.long()
    grid = torch.zeros(b, len(BOARD_CHANNELS), n, n, device=device, dtype=torch.float32)
    grid[:, 0] = walls
    agents = torch.arange(cfg.n_agents, device=device)
    other = (agents < cfg.n_seekers) != (agent[:, None] < cfg.n_seekers)
    channel = 2 + other.long() - (agents == agent[:, None]).long()
    y, x = pos.long().unbind(-1)
    grid[rows[:, None], channel, y, x] = 1
    holding = held[rows, agent]
    boxes = torch.arange(cfg.n_boxes, device=device)
    cells = box_pos.long()
    if cfg.n_long_boxes:
        length = cfg.long_box_length
        count = cfg.n_long_boxes * length
        offset = torch.arange(count, device=device)
        boxes = torch.cat([offset // length, boxes[cfg.n_long_boxes :]])
        cells = cells[:, boxes]
        cells[:, :count] += (box_shape[:, boxes[:count]] > 1) * (offset % length)[:, None]
    y, x = cells.unbind(-1)
    grid[rows[:, None], 4 + box_locked[:, boxes].long(), y, x] = 1
    grid[rows[:, None], 6, y, x] = (holding[:, None] == boxes).float()
    vector = grid.new_zeros(b, len(BOARD_VECTOR))
    vector[rows, facing[rows, agent].long()] = 1
    vector[:, 4] = holding >= 0
    vector[:, 5] = t / cfg.prep_steps
    return grid, vector


def render_env(env, agents):
    """Render live rows for agents (B,) on the device of the agent indices."""
    agents = torch.as_tensor(agents)

    def tensor(name):
        return torch.as_tensor(getattr(env.state, name), device=agents.device)

    return render(
        env.cfg,
        tensor("walls"),
        tensor("pos"),
        tensor("facing"),
        tensor("box_pos"),
        tensor("box_shape"),
        tensor("box_locked"),
        tensor("held"),
        tensor("t"),
        agents,
    )
