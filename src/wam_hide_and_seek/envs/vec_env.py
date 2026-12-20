"""Batched 2D grid hide-and-seek: ``B`` environments stepped together with NumPy.

Agents are ordered seekers first, then hiders (``env.agents``). Every array has a
batch axis ``B`` and, where it is per agent, an agent axis ``A`` next to it.

Rules:

* Each step all agents move at once (:class:`~.actions.Action`). A move into a wall
  fails. When two agents would end on the same cell, or swap cells, the movers
  involved stay where they are. A moving action sets the facing direction even if
  the move fails, so an agent can turn by walking into a wall.
* For the first ``prep_steps`` steps seekers cannot act and see nothing.
* After the preparation phase, each step gives hiders +1 when no seeker sees any
  hider and -1 otherwise; seekers get the opposite (team reward, zero-sum in 1 vs 1).
  Preparation steps give 0.
* Episodes always last ``max_steps`` steps and end by truncation. Finished
  environments are reset within the same ``step`` call: the returned observation is
  the first one of the new episode and the last one of the old episode is in
  ``info["final_obs"]`` (see :meth:`VecHideAndSeek.step`).

With ``cfg.n_boxes > 0`` there are boxes as well. They block movement and sight like
walls, so walking into one only turns the agent towards it. Agents act on the box in the
cell they face:

* GRAB takes hold of it, and GRAB again lets go. Agent and held box move as one rigid
  body in any direction without turning; if either of them is blocked, both stay. A
  locked box or one held by somebody else cannot be grabbed, and when several agents grab
  the same box at once nobody gets it.
* LOCK fixes the box in place, and LOCK again unlocks it. Only hiders can do this, and not
  while somebody else holds the box. A hider that locks the box it holds lets go of it.
  Locks take effect before grabs of the same step.

``cfg.n_long_boxes`` of the boxes (the first ones) cover several cells in a row or a
column. They follow the same rules and can be grabbed and locked at any of their cells.
"""

from dataclasses import dataclass

import numpy as np

from .actions import ACTION_DELTAS, DIRECTION_DELTAS, Action
from .config import EnvConfig
from .maps import MapPool
from .visibility import (
    build_ray_table,
    extract_windows,
    lookup_offsets,
    visible_from_windows,
)

# Channels of obs["grid"], each a 0/1 map of the egocentric window.
GRID_CHANNELS = (
    "visible",  # cells the agent sees now
    "wall",  # walls among the visible cells
    "out_of_board",  # cells outside the board (known from the agent's own position)
    "teammate",  # visible agents on the same team
    "opponent",  # visible agents on the other team
)
# Further channels in games with boxes. Boxes are not part of the "wall" channel.
BOX_GRID_CHANNELS = (
    "box",  # visible boxes
    "locked_box",  # the locked ones among them
)
# A further channel in games with long boxes, to tell them from single boxes side by side.
LONG_BOX_GRID_CHANNELS = ("long_box",)  # visible cells of long boxes
# Entries of obs["vector"].
VECTOR_FEATURES = (
    "is_prep",
    "time_left",  # fraction of the episode left, 1 -> 0
    "facing_up",
    "facing_right",
    "facing_down",
    "facing_left",
    "is_seeker",
)
BOX_VECTOR_FEATURES = ("holding",)  # in games with boxes: the agent holds a box

# Channels of VecHideAndSeek.board(), each a 0/1 map of the whole board.
BOARD_CHANNELS = (
    "wall",
    "seeker_up",  # seekers facing up, and so on in the order of Direction
    "seeker_right",
    "seeker_down",
    "seeker_left",
    "hider_up",
    "hider_right",
    "hider_down",
    "hider_left",
)
BOX_BOARD_CHANNELS = ("box", "locked_box", "box_held_by_seeker", "box_held_by_hider")
LONG_BOX_BOARD_CHANNELS = ("long_box",)

DEFAULT_POOL_SIZE = 1000


@dataclass
class EnvState:
    """Mutable state of all environments."""

    map_idx: np.ndarray  # (B,) index into the map pool
    walls: np.ndarray  # (B, H, W) bool
    pos: np.ndarray  # (B, A, 2) int64, (y, x)
    facing: np.ndarray  # (B, A) int64, Direction
    t: np.ndarray  # (B,) int64, steps taken in the current episode
    box_pos: np.ndarray  # (B, K, 2) int64, (y, x) of the top left cell
    box_shape: np.ndarray  # (B, K, 2) int64, height and width in cells
    box_locked: np.ndarray  # (B, K) bool
    held: np.ndarray  # (B, A) int64, index of the box each agent holds, -1 for none


class VecHideAndSeek:
    """``num_envs`` hide-and-seek games stepped together.

    Args:
        cfg: environment settings.
        num_envs: batch size ``B``.
        map_pool: maps to draw from at each reset. Defaults to
            ``DEFAULT_POOL_SIZE`` maps generated from ``seed``.
        seed: seed for map sampling, spawn positions and the default pool.
    """

    def __init__(
        self,
        cfg: EnvConfig,
        num_envs: int,
        map_pool: MapPool | None = None,
        seed: int | None = None,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if map_pool is None:
            pool_seed = seed if seed is not None else int(np.random.SeedSequence().entropy % 2**32)
            map_pool = MapPool.generate(cfg, DEFAULT_POOL_SIZE, seed=pool_seed)
        if map_pool.walls.shape[1:] != (cfg.grid_size, cfg.grid_size):
            raise ValueError(
                f"map pool has maps of shape {map_pool.walls.shape[1:]}, "
                f"expected {(cfg.grid_size, cfg.grid_size)}"
            )

        self.cfg = cfg
        self.num_envs = num_envs
        self.map_pool = map_pool
        self.table = build_ray_table(cfg.view_radius, cfg.view_angle)
        self.agents = [f"seeker_{i}" for i in range(cfg.n_seekers)] + [
            f"hider_{i}" for i in range(cfg.n_hiders)
        ]
        self.n_agents = cfg.n_agents
        self.is_seeker = np.arange(self.n_agents) < cfg.n_seekers  # (A,)
        self._same_team = self.is_seeker[:, None] == self.is_seeker[None, :]  # (A, A)
        # Every cell of every box has a place on one axis ``C``, box by box.
        sizes = np.ones(cfg.n_boxes, dtype=np.int64)
        sizes[: cfg.n_long_boxes] = cfg.long_box_length
        self.cell_box = np.repeat(np.arange(cfg.n_boxes), sizes)  # (C,) box of each cell
        self._first_cell = np.cumsum(sizes) - sizes  # (K,) index of the top left cell
        self._cell_offset = np.arange(cfg.n_box_cells) - self._first_cell[self.cell_box]  # (C,)
        if cfg.n_long_boxes:
            # A long box takes away at most n * n + 2 * n - 1 places from the others, those
            # that cross it and those in line with it, so enough places always leave one.
            n = cfg.long_box_length
            needed = (cfg.n_long_boxes - 1) * (n * n + 2 * n - 1) + 1
            places = self._long_box_places(~map_pool.walls).sum(axis=(1, 2, 3))
            if places.min() < needed:
                raise ValueError(
                    f"every map needs {needed} places for {cfg.n_long_boxes} long boxes, "
                    f"but one has only {places.min()}"
                )
        self._rng = np.random.default_rng(seed)
        self.state: EnvState | None = None

    # --- public API ------------------------------------------------------------

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        """Per-agent shape of ``obs["grid"]``: ``(C, S, S)``."""
        s = self.cfg.window_size
        channels = len(GRID_CHANNELS) + len(BOX_GRID_CHANNELS) * (self.cfg.n_boxes > 0)
        return (channels + len(LONG_BOX_GRID_CHANNELS) * (self.cfg.n_long_boxes > 0), s, s)

    @property
    def vector_size(self) -> int:
        return len(VECTOR_FEATURES) + len(BOX_VECTOR_FEATURES) * (self.cfg.n_boxes > 0)

    @property
    def n_actions(self) -> int:
        return self.cfg.n_actions

    @property
    def board_shape(self) -> tuple[int, int, int]:
        """Per-environment shape of :meth:`board`: ``(C, H, W)``."""
        n = self.cfg.grid_size
        channels = len(BOARD_CHANNELS) + len(BOX_BOARD_CHANNELS) * (self.cfg.n_boxes > 0)
        return (channels + len(LONG_BOX_BOARD_CHANNELS) * (self.cfg.n_long_boxes > 0), n, n)

    def board(self) -> np.ndarray:
        """Everything on the board of the current state, ``(B, C, H, W)`` uint8.

        This is privileged: agents only get the part they see (``obs``). The channels are
        ``BOARD_CHANNELS``, followed by ``BOX_BOARD_CHANNELS`` in games with boxes and
        ``LONG_BOX_BOARD_CHANNELS`` in games with long boxes.
        """
        s = self._require_state()
        board = np.zeros((self.num_envs, *self.board_shape), dtype=np.uint8)
        b = np.arange(self.num_envs)[:, None]
        board[:, 0] = s.walls
        channel = np.where(self.is_seeker, 1, 5) + s.facing
        board[b, channel, s.pos[..., 0], s.pos[..., 1]] = 1
        if self.cfg.n_boxes:
            cells = self.box_cells(s.box_pos, s.box_shape)
            y, x = cells[..., 0], cells[..., 1]  # (B, C)
            board[b, 9, y, x] = 1
            board[b, 10, y, x] = s.box_locked[:, self.cell_box]
            holds = s.held[:, :, None] == self.cell_box  # (B, A, C)
            board[b, 11, y, x] = holds[:, self.is_seeker].any(axis=1)
            board[b, 12, y, x] = holds[:, ~self.is_seeker].any(axis=1)
            if self.cfg.n_long_boxes:
                board[b, 13, y, x] = self.cell_box < self.cfg.n_long_boxes
        return board

    def box_cells(self, box_pos: np.ndarray, box_shape: np.ndarray) -> np.ndarray:
        """Cells ``(..., C, 2)`` covered by boxes at ``box_pos`` with ``box_shape``.

        Both are ``(..., K, 2)`` as in ``info``. Cell ``c`` belongs to box ``cell_box[c]``.
        """
        if not self.cfg.n_long_boxes:
            return box_pos
        along = (box_shape > 1)[..., self.cell_box, :]
        return box_pos[..., self.cell_box, :] + along * self._cell_offset[:, None]

    def reset(self, seed: int | None = None) -> tuple[dict, dict]:
        """Start new episodes in all environments.

        Returns:
            ``(obs, info)``: ``obs["grid"]`` is ``(B, A, C, S, S)`` uint8 and
            ``obs["vector"]`` is ``(B, A, F)`` float32; ``info`` is described in
            :meth:`step`.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        b, a, k, n = self.num_envs, self.n_agents, self.cfg.n_boxes, self.cfg.grid_size
        self.state = EnvState(
            map_idx=np.zeros(b, dtype=np.int64),
            walls=np.zeros((b, n, n), dtype=bool),
            pos=np.zeros((b, a, 2), dtype=np.int64),
            facing=np.zeros((b, a), dtype=np.int64),
            t=np.zeros(b, dtype=np.int64),
            box_pos=np.zeros((b, k, 2), dtype=np.int64),
            box_shape=np.ones((b, k, 2), dtype=np.int64),
            box_locked=np.zeros((b, k), dtype=bool),
            held=np.full((b, a), -1, dtype=np.int64),
        )
        self._reset_envs(np.ones(b, dtype=bool))
        obs, sees = self._observe()
        return obs, self._info(sees)

    def step(self, actions: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Advance all environments by one step.

        Args:
            actions: ``(B, A)`` int, one :class:`~.actions.Action` per agent.

        Returns:
            ``(obs, rewards, terminated, truncated, info)``:

            * ``rewards``: ``(B, A)`` float32.
            * ``terminated``: ``(B, A)`` bool, always False (episodes only time out).
            * ``truncated``: ``(B, A)`` bool, True on the last step of an episode.
            * ``info``: per-env arrays describing the state behind ``obs``:
              ``pos`` ``(B, A, 2)``, ``facing`` ``(B, A)``, ``t`` ``(B,)``,
              ``map_idx`` ``(B,)``, ``sees`` ``(B, A, A)`` (``sees[b, i, j]``:
              agent i sees agent j), ``box_pos`` ``(B, K, 2)`` (top left cell of
              each box), ``box_shape`` ``(B, K, 2)`` (height and width, see
              :meth:`box_cells`), ``box_locked`` ``(B, K)`` and ``held`` ``(B, A)``
              (index of the box an agent holds, -1 for none). When an episode ended,
              ``info`` also has
              ``final_obs`` and ``final_info`` (same keys, for the last state of the
              old episode) for the whole batch; use ``truncated`` to pick the
              environments that ended.
        """
        s = self._require_state()
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape != (self.num_envs, self.n_agents):
            raise ValueError(
                f"actions must have shape {(self.num_envs, self.n_agents)}, got {actions.shape}"
            )
        if actions.min() < 0 or actions.max() >= self.n_actions:
            raise ValueError(f"actions must be in [0, {self.n_actions})")

        prep = s.t < self.cfg.prep_steps  # (B,) phase of this step
        frozen = prep[:, None] & self.is_seeker[None, :]
        actions = np.where(frozen, Action.STAY, actions)
        if self.cfg.n_boxes:
            # Agents that use a box do not move in this step, so the order does not matter.
            self._use_boxes(actions)
        turning = (actions >= Action.UP) & (actions <= Action.LEFT) & (s.held < 0)
        s.facing = np.where(turning, actions - 1, s.facing)
        self._move(actions)
        s.t = s.t + 1

        obs, sees = self._observe()
        rewards = self._rewards(sees, prep)
        done = s.t >= self.cfg.max_steps
        truncated = np.broadcast_to(done[:, None], (self.num_envs, self.n_agents)).copy()
        terminated = np.zeros_like(truncated)
        info = self._info(sees)

        if done.any():
            info["final_obs"] = obs
            info["final_info"] = {k: v for k, v in info.items() if k != "final_obs"}
            self._reset_envs(done)
            obs, sees = self._observe()
            info.update(self._info(sees))
        return obs, rewards, terminated, truncated, info

    # --- internals -------------------------------------------------------------

    def _require_state(self) -> EnvState:
        if self.state is None:
            raise RuntimeError("call reset() before step()")
        return self.state

    def _reset_envs(self, mask: np.ndarray) -> None:
        """Start new episodes in the environments where ``mask`` is True."""
        s = self._require_state()
        idx = np.flatnonzero(mask)
        n, a = len(idx), self.n_agents
        n_long = self.cfg.n_long_boxes
        n_single = self.cfg.n_boxes - n_long

        map_idx = self.map_pool.sample(self._rng, n)
        walls = self.map_pool.walls[map_idx]
        taken = walls
        if n_long:
            s.box_pos[idx, :n_long], s.box_shape[idx, :n_long], taken = self._place_long(walls)
        if self.cfg.team_start_distance is None:
            cells = self._random_cells(taken, a + n_single)
        else:
            teams, taken = self._place_teams(walls, taken)
            cells = np.concatenate([teams, self._random_cells(taken, n_single)], axis=1)

        s.map_idx[idx] = map_idx
        s.walls[idx] = walls
        s.pos[idx] = cells[:, :a]
        s.facing[idx] = self._rng.integers(0, 4, size=(n, a))
        s.t[idx] = 0
        s.box_pos[idx, n_long:] = cells[:, a:]
        s.box_locked[idx] = False
        s.held[idx] = -1

    def _random_cells(
        self, taken: np.ndarray, count: int, prefer: np.ndarray | None = None
    ) -> np.ndarray:
        """``(N, count, 2)`` distinct random cells that are free on ``(N, H, W)`` boards.

        Cells where ``prefer`` is True are used up before any other.
        """
        n, size = len(taken), self.cfg.grid_size
        scores = self._rng.random((n, size * size))
        if prefer is not None:
            scores += prefer.reshape(n, -1)
        scores[taken.reshape(n, -1)] = -1.0
        cells = np.argsort(-scores, axis=1)[:, :count]
        return np.stack([cells // size, cells % size], axis=-1)

    def _place_teams(self, walls: np.ndarray, taken: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Start cells ``(N, A, 2)`` with every team close together, and the updated ``taken``.

        If boxes fill the surroundings of a team's first agent, the others start anywhere.
        """
        rows = np.arange(len(walls))[:, None]
        taken = taken.copy()
        teams = []
        for count in (self.cfg.n_seekers, self.cfg.n_hiders):
            first = self._random_cells(taken, 1)
            near = np.zeros_like(walls)
            near[rows, first[..., 0], first[..., 1]] = True
            taken |= near
            for _ in range(self.cfg.team_start_distance):
                grown = near.copy()
                grown[:, 1:] |= near[:, :-1]
                grown[:, :-1] |= near[:, 1:]
                grown[:, :, 1:] |= near[:, :, :-1]
                grown[:, :, :-1] |= near[:, :, 1:]
                near = grown & ~walls
            others = self._random_cells(taken, count - 1, prefer=near)
            taken[rows, others[..., 0], others[..., 1]] = True
            teams += [first, others]
        return np.concatenate(teams, axis=1), taken

    def _long_box_places(self, free: np.ndarray) -> np.ndarray:
        """Where a long box fits on ``(N, H, W)`` bool boards of free cells.

        Returns ``(N, 2, H, W)`` bool for the top left cell of a box along a column (0) and
        along a row (1).
        """
        places = np.stack([free, free], axis=1)
        for shift in range(1, self.cfg.long_box_length):
            places[:, 0, :-shift] &= free[:, shift:]
            places[:, 0, -shift:] = False
            places[:, 1, :, :-shift] &= free[:, :, shift:]
            places[:, 1, :, -shift:] = False
        return places

    def _place_long(self, walls: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Put the long boxes on ``(N, H, W)`` maps, each at a random place where it fits.

        Returns their ``(N, n_long, 2)`` positions and shapes, and the maps with the cells
        they cover marked as well.
        """
        n, size, length = len(walls), self.cfg.grid_size, self.cfg.long_box_length
        rows = np.arange(n)
        pos = np.zeros((n, self.cfg.n_long_boxes, 2), dtype=np.int64)
        shape = np.ones_like(pos)
        taken = walls.copy()
        for k in range(self.cfg.n_long_boxes):
            scores = self._rng.random((n, 2, size, size))
            scores[~self._long_box_places(~taken)] = -1.0
            best = scores.reshape(n, -1).argmax(axis=1)
            axis, y, x = np.unravel_index(best, scores.shape[1:])
            pos[:, k] = np.stack([y, x], axis=-1)
            shape[rows, k, axis] = length
            for i in range(length):
                taken[rows, y + i * (axis == 0), x + i * (axis == 1)] = True
        return pos, shape, taken

    def _per_box(self, cells: np.ndarray) -> np.ndarray:
        """Whether any cell of each box is True: ``(..., C)`` bool to ``(..., K)``."""
        if not self.cfg.n_long_boxes:
            return cells
        return np.logical_or.reduceat(cells, self._first_cell, axis=-1)

    def _use_boxes(self, actions: np.ndarray) -> None:
        """Apply the LOCK and GRAB actions to ``box_locked`` and ``held``."""
        s = self._require_state()
        boxes = np.arange(self.cfg.n_boxes)
        front = s.pos + DIRECTION_DELTAS[s.facing]
        cells = self.box_cells(s.box_pos, s.box_shape)
        faces = self._per_box((front[:, :, None] == cells[:, None, :]).all(axis=-1))  # (B, A, K)
        holds = s.held[:, :, None] == boxes
        held_by_other = holds.any(axis=1, keepdims=True) & ~holds

        locking = (actions == Action.LOCK) & ~self.is_seeker
        toggled = (locking[:, :, None] & faces & ~held_by_other).any(axis=1)  # (B, K)
        s.box_locked = s.box_locked ^ toggled
        locked = s.box_locked[:, None, :]

        grabbing = actions == Action.GRAB
        free = ~locked & ~holds.any(axis=1, keepdims=True)
        wants = (grabbing & (s.held < 0))[:, :, None] & faces & free
        gets = wants & (wants.sum(axis=1, keepdims=True) == 1)
        keeps = holds & ~grabbing[:, :, None] & ~locked
        holds = keeps | gets
        s.held = np.where(holds.any(axis=-1), holds.argmax(axis=-1), -1)

    def _move(self, actions: np.ndarray) -> None:
        """Move all agents and the boxes they hold at once, with collisions."""
        s = self._require_state()
        a, k = self.n_agents, self.cfg.n_boxes
        b = np.arange(self.num_envs)[:, None]
        # Agents and box cells are treated alike; ``mover`` is the agent that moves each one:
        # the agent itself or the holder of the box, and -1 for a box nobody holds.
        pos = np.concatenate([s.pos, self.box_cells(s.box_pos, s.box_shape)], axis=1)
        agents = np.arange(a)
        holder = np.full((self.num_envs, k), -1, dtype=np.int64)
        env_idx, agent_idx = np.nonzero(s.held >= 0)
        holder[env_idx, s.held[env_idx, agent_idx]] = agent_idx
        mover = np.concatenate(  # (B, A + C)
            [np.broadcast_to(agents, (self.num_envs, a)), holder[:, self.cell_box]], axis=1
        )
        moved_by = mover[:, None, :] == agents[:, None]  # (B, A, A + C)
        # Two things can collide unless the same agent moves both (free boxes never move).
        other = (mover[:, :, None] != mover[:, None, :]) | (mover[:, :, None] < 0)
        other &= ~np.eye(pos.shape[1], dtype=bool)

        delta = np.where((mover >= 0)[..., None], ACTION_DELTAS[actions][b, mover], 0)
        target = pos + delta
        # The border is always wall, so targets stay on the board.
        hit_wall = s.walls[b, target[..., 0], target[..., 1]]
        go = delta[:, :a].any(axis=-1) & ~(moved_by & hit_wall[:, None, :]).any(axis=-1)

        def positions() -> np.ndarray:
            return np.where(((mover >= 0) & go[b, mover])[..., None], target, pos)

        new = positions()
        # Each round stops at least one agent, so A + 1 rounds always settle.
        for _ in range(a + 1):
            same_cell = (new[:, :, None] == new[:, None, :]).all(axis=-1)
            into = (new[:, :, None] == pos[:, None, :]).all(axis=-1)  # i enters j's old cell
            swap = into & into.transpose(0, 2, 1)
            hit = ((same_cell | swap) & other).any(axis=-1)  # (B, A + C)
            stop = go & (moved_by & hit[:, None, :]).any(axis=-1)
            if not stop.any():
                break
            go &= ~stop
            new = positions()
        s.pos, s.box_pos = new[:, :a], new[:, a + self._first_cell]

    def _observe(self) -> tuple[dict, np.ndarray]:
        """Observations of all agents and who sees whom, ``(B, A, A)``."""
        s = self._require_state()
        cfg, r = self.cfg, self.cfg.view_radius
        b, a, size = self.num_envs, self.n_agents, cfg.grid_size
        blind = (s.t < cfg.prep_steps)[:, None] & self.is_seeker[None, :]  # (B, A)

        blocking = s.walls
        if cfg.n_boxes:
            cells = self.box_cells(s.box_pos, s.box_shape)
            blocking = s.walls.copy()
            blocking[np.arange(b)[:, None], cells[..., 0], cells[..., 1]] = True
        windows = extract_windows(blocking, s.pos, r, fill=True)
        vis = visible_from_windows(windows, s.facing, self.table) & ~blind[:, :, None, None]
        span = np.arange(-r, r + 1)
        ys = s.pos[..., 0, None] + span  # (B, A, S)
        xs = s.pos[..., 1, None] + span
        outside = ((ys < 0) | (ys >= size))[..., :, None] | ((xs < 0) | (xs >= size))[..., None, :]

        # Who sees whom: agent j's cell looked up in agent i's visible cells.
        seen, in_window, iy, ix = lookup_offsets(vis, s.pos, s.pos, r)
        sees = seen & in_window & ~np.eye(a, dtype=bool)  # (B, A_i, A_j)

        grid = np.zeros((b, a, *self.grid_shape), dtype=np.uint8)
        grid[:, :, 0] = vis
        grid[:, :, 1] = windows & vis
        grid[:, :, 2] = outside & ~blind[:, :, None, None]
        eb, ei, ej = np.nonzero(sees)
        channel = np.where(self._same_team[ei, ej], 3, 4)
        grid[eb, ei, channel, iy[eb, ei, ej], ix[eb, ei, ej]] = 1

        vector = np.zeros((b, a, self.vector_size), dtype=np.float32)
        vector[..., 0] = (s.t < cfg.prep_steps)[:, None]
        vector[..., 1] = (1.0 - s.t / cfg.max_steps)[:, None]
        vector[..., 2:6] = np.eye(4, dtype=np.float32)[s.facing]
        vector[..., 6] = self.is_seeker[None, :]

        if cfg.n_boxes:
            seen, in_window, iy, ix = lookup_offsets(vis, s.pos, cells, r)  # (B, A, C)
            eb, ei, ec = np.nonzero(seen & in_window)
            y, x, box = iy[eb, ei, ec], ix[eb, ei, ec], self.cell_box[ec]
            grid[eb, ei, 1, y, x] = 0
            grid[eb, ei, 5, y, x] = 1
            grid[eb, ei, 6, y, x] = s.box_locked[eb, box]
            if cfg.n_long_boxes:
                grid[eb, ei, 7, y, x] = box < cfg.n_long_boxes
            vector[..., 7] = s.held >= 0
        return {"grid": grid, "vector": vector}, sees

    def _rewards(self, sees: np.ndarray, prep: np.ndarray) -> np.ndarray:
        seekers, hiders = self.is_seeker, ~self.is_seeker
        found = sees[:, seekers][:, :, hiders].any(axis=(1, 2))  # (B,)
        hider_reward = np.where(found, -1.0, 1.0)
        rewards = np.where(self.is_seeker[None, :], -hider_reward[:, None], hider_reward[:, None])
        rewards[prep] = 0.0
        return rewards.astype(np.float32)

    def _info(self, sees: np.ndarray) -> dict:
        s = self._require_state()
        return {
            "pos": s.pos.copy(),
            "facing": s.facing.copy(),
            "t": s.t.copy(),
            "map_idx": s.map_idx.copy(),
            "sees": sees,
            "box_pos": s.box_pos.copy(),
            "box_shape": s.box_shape.copy(),
            "box_locked": s.box_locked.copy(),
            "held": s.held.copy(),
        }
