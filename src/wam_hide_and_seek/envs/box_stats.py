"""Statistics of how boxes are used, to tell which strategies have emerged."""

import numpy as np

from .vec_env import VecHideAndSeek

BOX_STATS = (
    "hider_carry",  # cells over which hiders carried boxes
    "seeker_carry",  # cells over which seekers carried boxes
    "locked_prep",  # locked boxes
    "locked_end",
    "closed_prep",  # share of hiders no seeker can walk to while all boxes stay in place
    "closed_end",
    "sheltered_prep",  # the same counting locked boxes only: seekers cannot get in at all
    "sheltered_end",
)


def reachable(free: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Cells 4-connected to a ``start`` cell through ``free`` cells, per board.

    Both arguments and the result are ``(B, H, W)`` bool. Start cells count as free, and
    the cells on the border of the board must not be free.
    """
    reached = start.copy()
    while True:
        grown = reached.copy()
        grown[:, 1:] |= reached[:, :-1]
        grown[:, :-1] |= reached[:, 1:]
        grown[:, :, 1:] |= reached[:, :, :-1]
        grown[:, :, :-1] |= reached[:, :, 1:]
        grown &= free | start
        if np.array_equal(grown, reached):
            return reached
        reached = grown


class BoxStatsEnv(VecHideAndSeek):
    """:class:`VecHideAndSeek` that also keeps the :data:`BOX_STATS` of every episode.

    ``episode_stats`` maps each name to a ``(B,)`` array of the last finished episode of
    every environment. Names ending in ``_prep`` describe the state after the last
    preparation step, those ending in ``_end`` the last state of the episode. The game
    itself is unchanged.

    Boxes start at random cells and can close a hider off by chance, so compare the values
    with those of random policies.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not self.cfg.n_boxes:
            raise ValueError("box statistics need n_boxes >= 1")
        if not self.cfg.prep_steps:
            raise ValueError("box statistics need prep_steps >= 1")
        self.episode_stats = {name: np.zeros(self.num_envs) for name in BOX_STATS}
        self._running = {name: np.zeros(self.num_envs) for name in BOX_STATS}

    def reset(self, seed: int | None = None) -> tuple[dict, dict]:
        for values in self._running.values():
            values[:] = 0
        return super().reset(seed)

    def step(self, actions: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, dict]:
        before = self._require_state()
        box_pos, held = before.box_pos.copy(), before.held.copy()
        walls = before.walls.copy()  # replaced in place when an episode ends
        out = super().step(actions)
        truncated, info = out[3], out[4]
        last = info.get("final_info", info)

        moved = (last["box_pos"] != box_pos).any(axis=-1)  # (B, K)
        carries = (held >= 0) & np.take_along_axis(moved, np.maximum(held, 0), axis=1)
        self._running["hider_carry"] += carries[:, ~self.is_seeker].sum(axis=1)
        self._running["seeker_carry"] += carries[:, self.is_seeker].sum(axis=1)

        done = truncated[:, 0]
        for suffix, envs in (("prep", last["t"] == self.cfg.prep_steps), ("end", done)):
            if envs.any():
                self._running[f"locked_{suffix}"][envs] = last["box_locked"][envs].sum(axis=1)
                for name, only_locked in (("closed", False), ("sheltered", True)):
                    share = self._cut_off(walls[envs], last, envs, only_locked)
                    self._running[f"{name}_{suffix}"][envs] = share
        for name, values in self._running.items():
            self.episode_stats[name][done] = values[done]
            values[done] = 0
        return out

    def _cut_off(
        self, walls: np.ndarray, info: dict, envs: np.ndarray, only_locked: bool
    ) -> np.ndarray:
        """Share of hiders that no seeker can reach in the environments ``envs``."""
        pos = info["pos"][envs]
        cells = self.box_cells(info["box_pos"][envs], info["box_shape"][envs])
        free = ~walls
        b, c = np.nonzero(info["box_locked"][envs][:, self.cell_box] | (not only_locked))
        free[b, cells[b, c, 0], cells[b, c, 1]] = False
        rows = np.arange(len(pos))[:, None]
        start = np.zeros_like(free)
        start[rows, pos[:, self.is_seeker, 0], pos[:, self.is_seeker, 1]] = True
        hiders = pos[:, ~self.is_seeker]
        return 1 - reachable(free, start)[rows, hiders[..., 0], hiders[..., 1]].mean(axis=1)
