"""Tests of boxes that cover several cells."""

import numpy as np
import pytest

from wam_hide_and_seek.envs import (
    BOX_GRID_CHANNELS,
    DIRECTION_DELTAS,
    GRID_CHANNELS,
    LONG_BOX_GRID_CHANNELS,
    Action,
    BoxStatsEnv,
    Direction,
    EnvConfig,
    HideAndSeekParallelEnv,
    MapPool,
    VecHideAndSeek,
    render_frame,
)
from wam_hide_and_seek.envs.render import BOX, HIDER, WALL

CH = {n: i for i, n in enumerate(GRID_CHANNELS + BOX_GRID_CHANNELS + LONG_BOX_GRID_CHANNELS)}
U, R, D, L, X = Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT, Action.STAY
G, K = Action.GRAB, Action.LOCK
COLUMN, ROW = (3, 1), (1, 3)  # shapes of a long box
AWAY = (1, 1)


def board_10x10(walls=()) -> MapPool:
    board = np.zeros((10, 10), dtype=bool)
    board[0, :] = board[-1, :] = board[:, 0] = board[:, -1] = True
    for y, x in walls:
        board[y, x] = True
    return MapPool(walls=board[None])


def make_env(
    pos, facing, boxes, shapes, walls=(), t: int = 20, env_class=VecHideAndSeek, **cfg_kwargs
) -> VecHideAndSeek:
    """One 10x10 game with everything placed by hand, long boxes first."""
    n_long = sum(shape != (1, 1) for shape in shapes)
    cfg = EnvConfig(grid_size=10, n_boxes=len(boxes), n_long_boxes=n_long, **cfg_kwargs)
    env = env_class(cfg, num_envs=1, map_pool=board_10x10(walls), seed=0)
    env.reset()
    env.state.pos[0] = pos
    env.state.facing[0] = facing
    env.state.box_pos[0] = boxes
    env.state.box_shape[0] = shapes
    env.state.t[0] = t
    return env


def act(env: VecHideAndSeek, *steps):
    for actions in steps:
        out = env.step(np.array([actions]))
    return out


def cells(env: VecHideAndSeek, box: int = 0) -> list:
    s = env.state
    return env.box_cells(s.box_pos, s.box_shape)[0][env.cell_box == box].tolist()


# --- placement -----------------------------------------------------------------------------


@pytest.mark.parametrize(("n_long", "length"), [(1, 2), (3, 3), (6, 3), (2, 4)])
def test_boxes_start_on_free_cells_of_their_own(n_long: int, length: int) -> None:
    cfg = EnvConfig(n_boxes=6, n_long_boxes=n_long, long_box_length=length, n_rooms=(1, 4))
    n = 500
    env = VecHideAndSeek(cfg, num_envs=n, map_pool=MapPool.generate(cfg, 50, seed=0), seed=0)
    _, info = env.reset()
    shape = info["box_shape"]
    assert (np.sort(shape[:, :n_long], axis=-1) == [1, length]).all()
    assert (shape[:, n_long:] == 1).all()
    covered = env.box_cells(info["box_pos"], shape)
    assert covered.shape == (n, cfg.n_box_cells, 2)
    everything = np.concatenate([info["pos"], covered], axis=1)
    b = np.arange(n)[:, None]
    assert not env.state.walls[b, everything[..., 0], everything[..., 1]].any()
    ids = np.sort(everything[..., 0] * 16 + everything[..., 1], axis=1)
    assert (np.diff(ids, axis=1) > 0).all()
    assert 0.4 < (shape[:, :n_long, 0] > 1).mean() < 0.6  # both directions are about as common


def test_maps_without_room_for_the_long_boxes_are_refused() -> None:
    walls = [(y, x) for y in range(1, 9) for x in range(1, 9) if y % 2 == 0 or x % 4 == 0]
    cfg = EnvConfig(grid_size=10, n_boxes=2, n_long_boxes=2)
    with pytest.raises(ValueError, match="long boxes"):
        VecHideAndSeek(cfg, num_envs=1, map_pool=board_10x10(walls))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_boxes": 2, "n_long_boxes": 3},
        {"n_boxes": 2, "n_long_boxes": -1},
        {"n_boxes": 2, "n_long_boxes": 1, "long_box_length": 1},
        {"n_boxes": 2, "n_long_boxes": 1, "long_box_length": 15},
    ],
)
def test_bad_settings_are_refused(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        EnvConfig(**kwargs)


# --- rules ---------------------------------------------------------------------------------


@pytest.mark.parametrize("top", [3, 4, 5])
def test_a_long_box_is_grabbed_and_carried_at_any_of_its_cells(top: int) -> None:
    env = make_env([AWAY, (5, 5)], [U, R - 1], [(top, 6)], [COLUMN])
    act(env, (X, G))
    assert env.state.held[0].tolist() == [-1, 0]
    act(env, (X, R), (X, U))
    assert env.state.pos[0, 1].tolist() == [4, 6]
    assert cells(env) == [[top - 1 + i, 7] for i in range(3)]


def test_a_wall_at_any_cell_stops_the_box_and_its_holder() -> None:
    env = make_env([AWAY, (5, 5)], [U, R - 1], [(5, 6)], [COLUMN], walls=[(7, 7)])
    act(env, (X, G), (X, R))
    assert env.state.pos[0, 1].tolist() == [5, 5]
    assert cells(env) == [[5, 6], [6, 6], [7, 6]]
    act(env, (X, U), (X, R))  # one up, only the last cell was in the way
    assert cells(env) == [[4, 7], [5, 7], [6, 7]]


def test_other_boxes_and_agents_stop_the_far_end() -> None:
    env = make_env([(7, 7), (5, 5)], [U, R - 1], [(5, 6)], [COLUMN])
    act(env, (X, G), (X, R))
    assert cells(env) == [[5, 6], [6, 6], [7, 6]]
    env = make_env([AWAY, (5, 5)], [U, R - 1], [(5, 6), (7, 7)], [COLUMN, (1, 1)])
    act(env, (X, G), (X, R))
    assert cells(env) == [[5, 6], [6, 6], [7, 6]]


def test_a_box_moves_along_its_own_length() -> None:
    env = make_env([AWAY, (5, 2)], [U, R - 1], [(5, 3)], [ROW])
    act(env, (X, G), (X, R), (X, R))
    assert env.state.pos[0, 1].tolist() == [5, 4]
    assert cells(env) == [[5, 5], [5, 6], [5, 7]]


def test_agents_cannot_walk_into_any_cell() -> None:
    env = make_env([AWAY, (4, 5)], [U, U - 1], [(5, 4)], [ROW])
    for column in (4, 5, 6):
        env.state.pos[0, 1] = (4, column)
        act(env, (X, D))
        assert env.state.pos[0, 1].tolist() == [4, column]


def test_lock_at_one_end_is_undone_at_the_other() -> None:
    env = make_env([AWAY, (3, 5)], [U, R - 1], [(3, 6)], [COLUMN])
    act(env, (X, K))
    assert env.state.box_locked[0].tolist() == [True]
    env.state.pos[0, 1] = (5, 5)
    act(env, (X, G))
    assert env.state.held[0].tolist() == [-1, -1]
    act(env, (X, K))
    assert env.state.box_locked[0].tolist() == [False]


def test_only_one_of_two_agents_gets_the_box() -> None:
    env = make_env([(3, 5), (5, 5)], [R - 1, R - 1], [(3, 6)], [COLUMN])
    act(env, (G, G))
    assert env.state.held[0].tolist() == [-1, -1]
    act(env, (G, X), (X, G))
    assert env.state.held[0].tolist() == [0, -1]


def test_rules_hold_in_random_games() -> None:
    cfg = EnvConfig(n_seekers=2, n_hiders=2, n_boxes=6, n_long_boxes=3, n_rooms=(1, 4))
    n, a = 64, 4
    env = VecHideAndSeek(cfg, num_envs=n, map_pool=MapPool.generate(cfg, 50, seed=0), seed=0)
    assert (env.grid_shape, env.vector_size, env.n_actions) == ((8, 11, 11), 8, 7)
    _, info = env.reset()
    rng = np.random.default_rng(0)
    b = np.arange(n)[:, None]
    long_moves = long_locks = 0
    for _ in range(3 * cfg.max_steps):
        before = info
        obs, _, _, truncated, info = env.step(
            rng.choice(7, size=(n, a), p=[0.05, 0.19, 0.19, 0.19, 0.19, 0.14, 0.05])
        )
        covered = env.box_cells(info["box_pos"], info["box_shape"])
        everything = np.concatenate([info["pos"], covered], axis=1)
        assert not env.state.walls[b, everything[..., 0], everything[..., 1]].any()
        ids = np.sort(everything[..., 0] * 16 + everything[..., 1], axis=1)
        assert (np.diff(ids, axis=1) > 0).all()  # everything on its own cells

        e, i = np.nonzero(info["held"] >= 0)
        held = info["held"][e, i]
        front = info["pos"][e, i] + DIRECTION_DELTAS[info["facing"][e, i]]
        touches = (covered[e] == front[:, None]).all(axis=-1) & (env.cell_box == held[:, None])
        assert touches.any(axis=1).all()  # holders face a cell of their box

        grid = obs["grid"].astype(bool)
        assert not (grid[:, :, CH["long_box"]] & ~grid[:, :, CH["box"]]).any()
        assert not (grid[:, :, CH["box"]] & ~grid[:, :, CH["visible"]]).any()

        if not truncated.any():
            moved = (info["box_pos"] != before["box_pos"]).any(axis=-1)
            carried = (before["held"][:, :, None] == np.arange(6)).any(axis=1)
            assert not (moved & ~carried).any()
            assert not (moved & before["box_locked"]).any()
            assert np.array_equal(info["box_shape"], before["box_shape"])
            long_moves += moved[:, :3].sum()
        long_locks += info["box_locked"][:, :3].sum()
    assert min(long_moves, long_locks) > 100


# --- vision, statistics and drawing --------------------------------------------------------


def test_a_long_box_hides_and_is_seen_in_its_own_channel() -> None:
    env = make_env([(5, 2), (5, 7)], [R - 1, L - 1], [(4, 5), (2, 2)], [COLUMN, (1, 1)])
    obs, rewards, *_ = act(env, (X, X))
    assert rewards[0].tolist() == [-1, 1]  # the middle of the box is between them
    grid = obs["grid"][0, 0]  # the seeker's window, centred on (5, 2)
    long_cells = np.argwhere(grid[CH["long_box"]]) - 5 + [5, 2]
    assert long_cells.tolist() == [[4, 5], [5, 5], [6, 5]]
    assert grid[CH["box"], 2, 5] == 1 and grid[CH["long_box"], 2, 5] == 0  # the box at (2, 2)
    assert not grid[CH["wall"]][grid[CH["box"]] > 0].any()


def test_a_locked_long_box_shuts_a_corner() -> None:
    # The hider in the 1x3 pocket at the top left is shut in by a box along the row below.
    walls = [(1, 4)]
    for locked, expected in ((True, 1.0), (False, 0.0)):
        env = make_env(
            [(8, 8), (1, 2)],
            [U - 1, D - 1],
            [(2, 1)],
            [ROW],
            walls=walls,
            t=0,
            env_class=BoxStatsEnv,
            prep_steps=1,
            max_steps=2,
        )
        env.state.box_locked[0] = locked
        act(env, (X, X), (X, X))
        assert env.episode_stats["sheltered_prep"][0] == expected
        assert env.episode_stats["closed_end"][0] == 1.0


def test_state_and_drawing_cover_every_cell() -> None:
    env = HideAndSeekParallelEnv(EnvConfig(n_boxes=3, n_long_boxes=2), n_maps=5)
    env.reset(seed=0)
    assert env.state()[3].sum() == 3 + 3 + 1

    img = render_frame(
        np.zeros((6, 6), dtype=bool),
        np.array([[1, 1], [3, 1]]),
        np.array([Direction.UP, Direction.RIGHT]),
        np.array([True, False]),
        np.ones((2, 11, 11), dtype=np.uint8),
        cell=24,
        box_pos=np.array([[0, 5], [3, 2]]),
        box_shape=np.array([COLUMN, ROW]),
        box_locked=np.array([True, False]),
        held=np.array([-1, 1]),
    )

    def pixel(y: int, x: int, dy: int = 12, dx: int = 12) -> list[int]:
        return img[y * 24 + dy, x * 24 + dx].tolist()

    box, wall, hider = (c.astype(int).tolist() for c in (BOX, WALL, HIDER))
    assert [pixel(y, 5) for y in range(3)] == [box, wall, box]  # the cross is in the middle
    assert pixel(0, 5, 23) == pixel(1, 5, 0) == box  # no border between its cells
    assert [pixel(3, x) for x in (2, 3, 4)] == [box] * 3
    assert pixel(3, 3, 2) == hider  # the holder's frame runs along the whole box
