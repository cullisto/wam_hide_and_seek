"""Tests of the rules, observations and drawing of boxes."""

import numpy as np
import pytest

from wam_hide_and_seek.envs import (
    BOX_GRID_CHANNELS,
    BOX_VECTOR_FEATURES,
    DIRECTION_DELTAS,
    GRID_CHANNELS,
    VECTOR_FEATURES,
    Action,
    Direction,
    EnvConfig,
    HideAndSeekParallelEnv,
    MapPool,
    VecHideAndSeek,
    render_frame,
)
from wam_hide_and_seek.envs.render import BOX, HIDER, WALL

CH = {name: i for i, name in enumerate(GRID_CHANNELS + BOX_GRID_CHANNELS)}
HOLDING = len(VECTOR_FEATURES)
S, H = 0, 1  # agent indices in the 1 vs 1 setting: seeker, hider
U, R, D, L, X = Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT, Action.STAY
G, K = Action.GRAB, Action.LOCK


def make_env(pos, boxes, facing, walls=(), t: int = 20, **cfg_kwargs) -> VecHideAndSeek:
    """One 10x10 game with everything placed by hand."""
    cfg = EnvConfig(grid_size=10, n_boxes=len(boxes), **cfg_kwargs)
    board = np.zeros((10, 10), dtype=bool)
    board[0, :] = board[-1, :] = board[:, 0] = board[:, -1] = True
    for y, x in walls:
        board[y, x] = True
    env = VecHideAndSeek(cfg, num_envs=1, map_pool=MapPool(walls=board[None]), seed=0)
    env.reset()
    env.state.pos[0] = pos
    env.state.facing[0] = facing
    env.state.box_pos[0] = boxes
    env.state.t[0] = t
    return env


def act(env: VecHideAndSeek, *steps):
    """Take steps of one action per agent; returns the result of the last one."""
    for actions in steps:
        out = env.step(np.array([actions]))
    return out


def board(env: VecHideAndSeek) -> tuple[list, list]:
    return env.state.pos[0].tolist(), env.state.box_pos[0].tolist()


# The hider at (5, 5) faces the box at (5, 6); the seeker is out of the way.
AWAY = (1, 1)


def hider_and_box(**kwargs) -> VecHideAndSeek:
    facing = kwargs.pop("facing", (Direction.UP, Direction.RIGHT))
    return make_env((AWAY, (5, 5)), [(5, 6)], facing, **kwargs)


# --- moving boxes --------------------------------------------------------------------


def test_walking_into_a_box_only_turns_the_agent() -> None:
    env = hider_and_box(facing=(Direction.UP, Direction.UP))
    act(env, (X, R))
    assert board(env) == ([[1, 1], [5, 5]], [[5, 6]])
    assert env.state.facing[0, H] == Direction.RIGHT


@pytest.mark.parametrize("move", [U, R, D, L])
def test_held_box_moves_with_the_agent_without_turning(move: Action) -> None:
    env = hider_and_box()
    act(env, (X, G), (X, move))
    dy, dx = DIRECTION_DELTAS[move - 1]
    assert board(env) == ([[1, 1], [5 + dy, 5 + dx]], [[5 + dy, 6 + dx]])
    assert env.state.facing[0, H] == Direction.RIGHT


def test_released_box_stays() -> None:
    env = hider_and_box()
    act(env, (X, G), (X, G))
    assert env.state.held[0].tolist() == [-1, -1]
    act(env, (X, L))
    assert board(env) == ([[1, 1], [5, 4]], [[5, 6]])


def test_grab_needs_a_faced_box() -> None:
    env = hider_and_box(facing=(Direction.UP, Direction.LEFT))
    act(env, (X, G))
    assert env.state.held[0].tolist() == [-1, -1]


@pytest.mark.parametrize(
    "wall, move",
    [((5, 7), R), ((4, 6), U), ((4, 5), U)],
    ids=["box-ahead", "box-sideways", "agent-sideways"],
)
def test_wall_stops_agent_and_box_together(wall, move) -> None:
    env = hider_and_box(walls=[wall])
    act(env, (X, G), (X, move))
    assert board(env) == ([[1, 1], [5, 5]], [[5, 6]])


def test_boxes_and_agents_stop_a_held_box() -> None:
    env = make_env((AWAY, (5, 5)), [(5, 6), (5, 7)], (0, Direction.RIGHT))
    act(env, (X, G), (X, R))
    assert board(env) == ([[1, 1], [5, 5]], [[5, 6], [5, 7]])
    env = make_env(((4, 6), (5, 5)), [(5, 6)], (0, Direction.RIGHT))
    act(env, (X, G), (X, U))  # the seeker stands where the box would go
    assert board(env) == ([[4, 6], [5, 5]], [[5, 6]])


def test_held_box_and_agent_cannot_swap_or_share_a_cell() -> None:
    # The seeker walks left into the box that comes towards it.
    env = make_env(((5, 7), (5, 5)), [(5, 6)], (Direction.UP, Direction.RIGHT))
    act(env, (X, G), (L, R))
    assert board(env) == ([[5, 7], [5, 5]], [[5, 6]])
    env = make_env(((5, 8), (5, 5)), [(5, 6)], (Direction.UP, Direction.RIGHT))
    act(env, (X, G), (L, R))  # both want (5, 7)
    assert board(env) == ([[5, 8], [5, 5]], [[5, 6]])


def test_following_a_moving_box_is_allowed() -> None:
    env = make_env(((5, 7), (5, 5)), [(5, 6)], (Direction.UP, Direction.RIGHT))
    act(env, (X, G), (L, L))
    assert board(env) == ([[5, 6], [5, 4]], [[5, 5]])


def test_only_one_agent_holds_a_box() -> None:
    env = make_env(((5, 7), (5, 5)), [(5, 6)], (Direction.LEFT, Direction.RIGHT))
    act(env, (G, G))  # at the same time: nobody gets it
    assert env.state.held[0].tolist() == [-1, -1]
    act(env, (G, X), (X, G))
    assert env.state.held[0].tolist() == [0, -1]


# --- locking ---------------------------------------------------------------------------


def test_locked_box_cannot_be_moved_until_a_hider_unlocks_it() -> None:
    env = make_env(((5, 7), (5, 5)), [(5, 6)], (Direction.LEFT, Direction.RIGHT))
    act(env, (X, K))
    assert env.state.box_locked[0].tolist() == [True]
    act(env, (G, G))
    assert env.state.held[0].tolist() == [-1, -1]
    act(env, (K, X))  # seekers cannot unlock
    assert env.state.box_locked[0].tolist() == [True]
    act(env, (X, K), (G, X))
    assert env.state.box_locked[0].tolist() == [False]
    assert env.state.held[0].tolist() == [0, -1]


def test_seekers_cannot_lock() -> None:
    env = make_env(((5, 5), AWAY), [(5, 6)], (Direction.RIGHT, Direction.UP))
    act(env, (K, X))
    assert env.state.box_locked[0].tolist() == [False]


def test_locking_the_held_box_lets_go_of_it() -> None:
    env = hider_and_box()
    act(env, (X, G), (X, K), (X, L))
    assert env.state.held[0].tolist() == [-1, -1]
    assert board(env) == ([[1, 1], [5, 4]], [[5, 6]])


def test_box_held_by_the_seeker_cannot_be_locked() -> None:
    env = make_env(((5, 7), (5, 5)), [(5, 6)], (Direction.LEFT, Direction.RIGHT))
    act(env, (G, X), (X, K))
    assert env.state.box_locked[0].tolist() == [False]
    assert env.state.held[0].tolist() == [0, -1]


def test_lock_wins_over_a_grab_in_the_same_step() -> None:
    env = make_env(((5, 7), (5, 5)), [(5, 6)], (Direction.LEFT, Direction.RIGHT))
    act(env, (G, K))
    assert env.state.box_locked[0].tolist() == [True]
    assert env.state.held[0].tolist() == [-1, -1]


def test_two_hiders_locking_at_once_lock_the_box() -> None:
    env = make_env(
        (AWAY, (5, 5), (5, 7)), [(5, 6)], (0, Direction.RIGHT, Direction.LEFT), n_hiders=2
    )
    act(env, (X, K, K))
    assert env.state.box_locked[0].tolist() == [True]


def test_seeker_cannot_use_boxes_during_prep() -> None:
    env = make_env(((5, 5), AWAY), [(5, 6)], (Direction.RIGHT, Direction.UP), t=0)
    act(env, (G, X))
    assert env.state.held[0].tolist() == [-1, -1]


# --- observations ------------------------------------------------------------------------


def test_box_blocks_sight_and_is_observed() -> None:
    env = make_env(((5, 3), (5, 7)), [(5, 5)], (Direction.UP, Direction.UP))
    obs, rew, _, _, info = act(env, (X, X))
    assert rew[0].tolist() == [-1.0, 1.0] and not info["sees"].any()
    seeker = obs["grid"][0, S]
    assert seeker.shape[0] == len(CH)
    assert seeker[CH["visible"], 5, 7] == 1 and seeker[CH["box"], 5, 7] == 1
    assert seeker[CH["wall"], 5, 7] == 0 and seeker[CH["box"]].sum() == 1
    assert seeker[CH["visible"], 5, 8] == 0  # behind the box
    assert not seeker[CH["locked_box"]].any()


def test_locked_and_held_boxes_are_observed() -> None:
    assert BOX_VECTOR_FEATURES == ("holding",)
    env = hider_and_box()
    obs, *_ = act(env, (X, G))
    assert obs["vector"][0, :, HOLDING].tolist() == [0.0, 1.0]
    obs, *_ = act(env, (X, K))
    assert obs["vector"][0, :, HOLDING].tolist() == [0.0, 0.0]
    assert obs["grid"][0, H, CH["locked_box"], 5, 6] == 1


def test_box_behind_a_wall_is_not_observed() -> None:
    env = make_env(((5, 3), AWAY), [(5, 6)], (0, 0), walls=[(y, 5) for y in range(1, 9)])
    obs, *_ = act(env, (X, X))
    assert not obs["grid"][0, S, CH["box"]].any()


# --- whole games -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pool() -> MapPool:
    return MapPool.generate(EnvConfig(), n_maps=50, seed=0)


def test_without_boxes_spaces_are_unchanged(pool: MapPool) -> None:
    env = VecHideAndSeek(EnvConfig(), num_envs=2, map_pool=pool, seed=0)
    assert (env.grid_shape, env.vector_size, env.n_actions) == ((5, 11, 11), 7, 5)
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.full((2, 2), Action.GRAB))
    with pytest.raises(ValueError):
        EnvConfig(n_boxes=-1)


def test_boxes_do_not_change_the_start_positions(pool: MapPool) -> None:
    plain = VecHideAndSeek(EnvConfig(), num_envs=32, map_pool=pool, seed=3)
    boxes = VecHideAndSeek(EnvConfig(n_boxes=2), num_envs=32, map_pool=pool, seed=3)
    (_, a), (_, b) = plain.reset(), boxes.reset()
    for key in ("map_idx", "pos", "facing"):
        assert np.array_equal(a[key], b[key])


def test_rules_hold_in_random_games(pool: MapPool) -> None:
    cfg = EnvConfig(n_seekers=2, n_hiders=2, n_boxes=6)
    n, a, k = 64, 4, 6
    env = VecHideAndSeek(cfg, num_envs=n, map_pool=pool, seed=0)
    assert (env.grid_shape, env.vector_size, env.n_actions) == ((7, 11, 11), 8, 7)
    _, info = env.reset()
    rng = np.random.default_rng(0)
    b = np.arange(n)[:, None]
    grabbed = moved_boxes = locked_boxes = 0
    # GRAB lets go as well, so a low probability makes agents carry boxes for a while.
    for _ in range(3 * cfg.max_steps):
        before = info
        obs, _, _, truncated, info = env.step(
            rng.choice(7, size=(n, a), p=[0.05, 0.19, 0.19, 0.19, 0.19, 0.14, 0.05])
        )
        pos, box = info["pos"], info["box_pos"]
        walls = env.state.walls
        both = np.concatenate([pos, box], axis=1)
        assert not walls[b, both[..., 0], both[..., 1]].any()
        cells = np.sort(both[..., 0] * 16 + both[..., 1], axis=1)
        assert (np.diff(cells, axis=1) > 0).all()  # everything on its own cell

        e, i = np.nonzero(info["held"] >= 0)
        held = info["held"][e, i]
        assert len(set(zip(e, held, strict=True))) == len(e)  # one holder per box
        assert np.array_equal(box[e, held], pos[e, i] + DIRECTION_DELTAS[info["facing"][e, i]])
        assert not info["box_locked"][e, held].any()
        assert not (info["held"][info["t"] <= cfg.prep_steps][:, :2] >= 0).any()

        channels = obs["grid"].astype(bool)
        assert not (channels[:, :, CH["box"]] & channels[:, :, CH["wall"]]).any()
        assert not (channels[:, :, CH["box"]] & ~channels[:, :, CH["visible"]]).any()
        assert not (channels[:, :, CH["locked_box"]] & ~channels[:, :, CH["box"]]).any()

        if not truncated.any():
            moved = (box != before["box_pos"]).any(axis=-1)
            carried = (before["held"][:, :, None] == np.arange(k)).any(axis=1)
            assert not (moved & ~carried).any()  # boxes never move on their own
            assert not (moved & before["box_locked"]).any()
            moved_boxes += moved.sum()
        else:
            assert (info["held"] == -1).all() and not info["box_locked"].any()
        grabbed += len(e)
        locked_boxes += info["box_locked"].sum()
    assert min(grabbed, moved_boxes, locked_boxes) > 100  # the checks above had work to do


# --- wrapper and drawing -------------------------------------------------------------------


def test_state_has_box_channels() -> None:
    env = HideAndSeekParallelEnv(EnvConfig(n_boxes=3), n_maps=5)
    _, infos = env.reset(seed=0)
    state = env.state()
    assert env.state_space.contains(state) and state.shape == (5, 16, 16)
    assert state[3].sum() == 3 and state[4].sum() == 0
    assert not (state[3] & state[:3].any(axis=0)).any()
    assert infos["hider_0"]["held"] == -1


def test_boxes_are_drawn() -> None:
    walls = np.zeros((6, 6), dtype=bool)
    pos, facing = np.array([[1, 1], [3, 1]]), np.array([Direction.UP, Direction.RIGHT])
    img = render_frame(
        walls,
        pos,
        facing,
        np.array([True, False]),
        np.ones((2, 11, 11), dtype=np.uint8),
        cell=24,
        box_pos=np.array([[1, 4], [2, 4], [3, 2]]),
        box_locked=np.array([False, True, False]),
        held=np.array([-1, 2]),
    )

    def pixel(y: int, x: int, dy: int, dx: int) -> list[int]:
        return img[y * 24 + dy, x * 24 + dx].tolist()

    def rgb(color: np.ndarray) -> list[int]:
        return color.astype(int).tolist()

    assert pixel(1, 4, 12, 12) == rgb(BOX)
    assert pixel(2, 4, 12, 12) == rgb(WALL)  # the cross of a locked box
    assert pixel(3, 2, 12, 12) == rgb(BOX)
    assert pixel(3, 2, 2, 12) == rgb(HIDER)  # the holder's frame
    assert pixel(1, 4, 2, 12) == rgb(BOX)
