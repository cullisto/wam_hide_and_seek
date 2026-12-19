"""Tests of teams that start close together."""

import numpy as np
import pytest

from wam_hide_and_seek.envs import EnvConfig, MapPool, VecHideAndSeek
from wam_hide_and_seek.envs.box_stats import reachable


def steps_apart(walls: np.ndarray, start: np.ndarray, end: np.ndarray) -> int:
    """Length of the shortest walk between two cells of one map."""
    seen = np.zeros_like(walls)
    seen[tuple(start)] = True
    for distance in range(walls.size):
        if seen[tuple(end)]:
            return distance
        grown = seen.copy()
        for axis in (0, 1):
            for shift in (1, -1):
                grown |= np.roll(seen, shift, axis=axis)  # the border is wall
        seen = grown & ~walls
    raise AssertionError("the cells are not connected")


@pytest.mark.parametrize("distance", [1, 2, 4])
def test_teammates_start_close_and_teams_anywhere(distance: int) -> None:
    cfg = EnvConfig(
        n_seekers=2,
        n_hiders=3,
        n_boxes=6,
        n_long_boxes=3,
        n_rooms=(1, 4),
        team_start_distance=distance,
    )
    n = 300
    env = VecHideAndSeek(cfg, num_envs=n, map_pool=MapPool.generate(cfg, 50, seed=0), seed=0)
    _, info = env.reset()
    pos, walls = info["pos"], env.state.walls
    far = [
        steps_apart(walls[b], pos[b, first], pos[b, other]) > distance
        for b in range(n)
        for first, other in ((0, 1), (2, 3), (2, 4))
    ]
    assert np.mean(far) < (0.15 if distance == 1 else 0.01)  # only when boxes are in the way
    between = np.abs(pos[:, 0] - pos[:, 2]).sum(axis=-1)
    assert between.mean() > 6 and between.max() > 15

    everything = np.concatenate([pos, env.box_cells(info["box_pos"], info["box_shape"])], axis=1)
    b = np.arange(n)[:, None]
    assert not walls[b, everything[..., 0], everything[..., 1]].any()
    cells = np.sort(everything[..., 0] * 16 + everything[..., 1], axis=1)
    assert (np.diff(cells, axis=1) > 0).all()
    start = np.zeros_like(walls)
    start[np.arange(n), pos[:, 0, 0], pos[:, 0, 1]] = True
    assert (reachable(~walls, start) == ~walls).all()


def test_later_episodes_start_the_same_way() -> None:
    cfg = EnvConfig(n_seekers=2, n_hiders=2, team_start_distance=2, max_steps=3, prep_steps=1)
    env = VecHideAndSeek(cfg, num_envs=200, map_pool=MapPool.generate(cfg, 50, seed=0), seed=0)
    env.reset()
    for _ in range(3):
        info = env.step(np.zeros((200, 4), dtype=int))[4]
    assert "final_info" in info and (info["t"] == 0).all()
    pos = info["pos"]
    assert (np.abs(pos[:, 0] - pos[:, 1]).sum(axis=-1) <= 2).all()
    assert (np.abs(pos[:, 2] - pos[:, 3]).sum(axis=-1) <= 2).all()


def test_distance_must_be_positive() -> None:
    with pytest.raises(ValueError):
        EnvConfig(team_start_distance=0)
