"""Tests of the full board given to the central critic."""

import numpy as np
import pytest

from wam_hide_and_seek.envs import (
    BOARD_CHANNELS,
    BOX_BOARD_CHANNELS,
    LONG_BOX_BOARD_CHANNELS,
    Direction,
    EnvConfig,
    MapPool,
    VecHideAndSeek,
)

CH = {n: i for i, n in enumerate(BOARD_CHANNELS + BOX_BOARD_CHANNELS + LONG_BOX_BOARD_CHANNELS)}


def empty_map() -> MapPool:
    walls = np.zeros((10, 10), dtype=bool)
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    return MapPool(walls=walls[None])


def marked(board: np.ndarray, channel: str) -> list[tuple[int, int]]:
    return [tuple(cell) for cell in np.argwhere(board[CH[channel]]).tolist()]


def test_board_shows_everything() -> None:
    cfg = EnvConfig(grid_size=10, n_seekers=2, n_hiders=2, n_boxes=4, n_long_boxes=1)
    env = VecHideAndSeek(cfg, num_envs=2, map_pool=empty_map(), seed=0)
    env.reset()
    s = env.state
    s.pos[1] = [(1, 1), (1, 8), (8, 1), (8, 8)]
    s.facing[1] = [Direction.RIGHT, Direction.DOWN, Direction.UP, Direction.UP]
    s.box_pos[1] = [(4, 3), (2, 8), (7, 8), (6, 6)]
    s.box_shape[1, 0] = (1, 3)
    s.box_locked[1] = [True, False, False, False]
    s.held[1] = [-1, 1, -1, 2]
    board = env.board()
    assert board.shape == (2, *env.board_shape) and board.dtype == np.uint8
    expected = {
        "seeker_right": [(1, 1)],
        "seeker_down": [(1, 8)],
        "hider_up": [(8, 1), (8, 8)],
        "box": [(2, 8), (4, 3), (4, 4), (4, 5), (6, 6), (7, 8)],
        "locked_box": [(4, 3), (4, 4), (4, 5)],
        "box_held_by_seeker": [(2, 8)],
        "box_held_by_hider": [(7, 8)],
        "long_box": [(4, 3), (4, 4), (4, 5)],
    }
    assert np.array_equal(board[1, CH["wall"]], s.walls[1])
    for channel in CH.keys() - {"wall"}:
        assert marked(board[1], channel) == expected.get(channel, []), channel


@pytest.mark.parametrize(("n_boxes", "n_long", "channels"), [(0, 0, 9), (2, 0, 13), (2, 1, 14)])
def test_board_channels_depend_on_boxes(n_boxes: int, n_long: int, channels: int) -> None:
    cfg = EnvConfig(grid_size=10, n_boxes=n_boxes, n_long_boxes=n_long)
    env = VecHideAndSeek(cfg, num_envs=3, map_pool=empty_map(), seed=0)
    env.reset()
    assert env.board().shape == (3, channels, 10, 10) == (3, *env.board_shape)
