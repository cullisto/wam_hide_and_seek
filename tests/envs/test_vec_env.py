import numpy as np
import pytest

from wam_hide_and_seek.envs import (
    GRID_CHANNELS,
    VECTOR_FEATURES,
    Action,
    Direction,
    EnvConfig,
    MapPool,
    VecHideAndSeek,
)

CH = {name: i for i, name in enumerate(GRID_CHANNELS)}
VEC = {name: i for i, name in enumerate(VECTOR_FEATURES)}
S, H = 0, 1  # agent indices in the 1 vs 1 setting: seeker, hider
U, R, D, L, X = Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT, Action.STAY


def empty_walls(n: int) -> np.ndarray:
    walls = np.zeros((n, n), dtype=bool)
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    return walls


def make_env(
    walls: np.ndarray | None = None,
    pos=((3, 3), (3, 6)),
    facing=None,
    t: int = 20,
    **cfg_kwargs,
) -> VecHideAndSeek:
    """A single environment on a fixed map with agents placed by hand."""
    cfg_kwargs.setdefault("grid_size", 10 if walls is None else walls.shape[0])
    cfg = EnvConfig(**cfg_kwargs)
    walls = empty_walls(cfg.grid_size) if walls is None else walls
    env = VecHideAndSeek(cfg, num_envs=1, map_pool=MapPool(walls=walls[None]), seed=0)
    env.reset()
    env.state.pos[0] = np.array(pos)
    env.state.facing[0] = Direction.UP if facing is None else np.array(facing)
    env.state.t[0] = t
    return env


def step1(env: VecHideAndSeek, *actions: int):
    """Step a single-env batch; returns per-agent arrays without the batch axis."""
    obs, rew, term, trunc, info = env.step(np.array([actions]))
    return obs, rew[0], term[0], trunc[0], info


# --- reset -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def pool() -> MapPool:
    return MapPool.generate(EnvConfig(), n_maps=50, seed=0)


def test_reset_shapes_and_spawns(pool: MapPool) -> None:
    cfg = EnvConfig(n_seekers=2, n_hiders=2)
    env = VecHideAndSeek(cfg, num_envs=64, map_pool=pool, seed=0)
    obs, info = env.reset()
    assert env.agents == ["seeker_0", "seeker_1", "hider_0", "hider_1"]
    assert obs["grid"].shape == (64, 4, len(GRID_CHANNELS), 11, 11)
    assert obs["grid"].dtype == np.uint8
    assert obs["vector"].shape == (64, 4, len(VECTOR_FEATURES))
    assert obs["vector"].dtype == np.float32

    s = env.state
    b = np.arange(64)[:, None]
    assert not s.walls[b, s.pos[..., 0], s.pos[..., 1]].any()  # on free cells
    cells = s.pos[..., 0] * cfg.grid_size + s.pos[..., 1]
    assert all(len(set(row)) == 4 for row in cells)  # distinct
    assert (s.t == 0).all()
    assert np.array_equal(s.walls, pool.walls[s.map_idx])


def test_same_seed_same_rollout(pool: MapPool) -> None:
    def rollout(seed: int) -> list[np.ndarray]:
        env = VecHideAndSeek(EnvConfig(), num_envs=8, map_pool=pool, seed=seed)
        obs, _ = env.reset()
        rng = np.random.default_rng(0)
        out = [obs["grid"]]
        for _ in range(100):
            obs, rew, *_ = env.step(rng.integers(0, 5, size=(8, 2)))
            out += [obs["grid"], rew]
        return out

    a, b, c = rollout(1), rollout(1), rollout(2)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c, strict=True))


def test_rejects_bad_actions(pool: MapPool) -> None:
    env = VecHideAndSeek(EnvConfig(), num_envs=2, map_pool=pool, seed=0)
    with pytest.raises(RuntimeError):
        env.step(np.zeros((2, 2), dtype=int))
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.zeros((2, 3), dtype=int))
    with pytest.raises(ValueError):
        env.step(np.full((2, 2), 5))


# --- movement ----------------------------------------------------------------------


def test_moves_and_facing() -> None:
    env = make_env(pos=((3, 3), (6, 6)))
    step1(env, R, D)
    assert env.state.pos[0].tolist() == [[3, 4], [7, 6]]
    assert env.state.facing[0].tolist() == [Direction.RIGHT, Direction.DOWN]
    step1(env, X, X)  # staying keeps the facing
    assert env.state.facing[0].tolist() == [Direction.RIGHT, Direction.DOWN]


def test_wall_blocks_move_but_turns_agent() -> None:
    walls = empty_walls(10)
    walls[3, 4] = True
    env = make_env(walls, pos=((3, 3), (1, 1)))
    step1(env, R, U)  # into an inner wall / into the border
    assert env.state.pos[0].tolist() == [[3, 3], [1, 1]]
    assert env.state.facing[0].tolist() == [Direction.RIGHT, Direction.UP]


def test_same_target_cell_blocks_both() -> None:
    env = make_env(pos=((3, 3), (3, 5)))
    step1(env, R, L)
    assert env.state.pos[0].tolist() == [[3, 3], [3, 5]]


def test_swap_blocks_both() -> None:
    env = make_env(pos=((3, 3), (3, 4)))
    step1(env, R, L)
    assert env.state.pos[0].tolist() == [[3, 3], [3, 4]]


def test_cannot_enter_occupied_cell() -> None:
    env = make_env(pos=((3, 3), (3, 4)))
    step1(env, R, X)
    assert env.state.pos[0].tolist() == [[3, 3], [3, 4]]


def test_following_into_a_vacated_cell_is_allowed() -> None:
    env = make_env(pos=((3, 3), (3, 4)))
    step1(env, R, R)
    assert env.state.pos[0].tolist() == [[3, 4], [3, 5]]


def test_blocked_chain_unwinds() -> None:
    # Seeker follows hider 0, whose move is blocked by hider 1 standing still.
    cfg = {"n_hiders": 2}
    env = make_env(pos=((3, 3), (3, 4), (3, 5)), facing=(0, 0, 0), **cfg)
    step1(env, R, R, X)
    assert env.state.pos[0].tolist() == [[3, 3], [3, 4], [3, 5]]


# --- preparation phase ---------------------------------------------------------------


def test_seeker_is_frozen_and_blind_during_prep() -> None:
    env = make_env(pos=((3, 3), (3, 5)), facing=(Direction.RIGHT, Direction.LEFT), t=0)
    obs, rew, *_ = step1(env, D, X)
    assert env.state.pos[0, S].tolist() == [3, 3]
    assert env.state.facing[0, S] == Direction.RIGHT
    assert rew.tolist() == [0.0, 0.0]
    assert not obs["grid"][0, S].any()  # seeker sees nothing
    assert obs["grid"][0, H, CH["opponent"]].any()  # hider sees the seeker
    assert obs["vector"][0, :, VEC["is_prep"]].tolist() == [1.0, 1.0]


def test_prep_ends_after_prep_steps() -> None:
    env = make_env(t=0, prep_steps=3)
    for _ in range(2):
        _, rew, *_ = step1(env, X, X)
        assert rew.tolist() == [0.0, 0.0]
    obs, rew, *_ = step1(env, X, X)  # last prep step: no reward, but the seeker sees again
    assert rew.tolist() == [0.0, 0.0]
    assert obs["grid"][0, S, CH["visible"]].any()
    assert obs["vector"][0, S, VEC["is_prep"]] == 0.0
    _, rew, *_ = step1(env, X, X)  # first rewarded step; the hider is in plain sight
    assert rew.tolist() == [1.0, -1.0]


# --- rewards and observations --------------------------------------------------------


def test_reward_when_seeker_sees_hider() -> None:
    env = make_env(pos=((3, 3), (3, 6)))
    obs, rew, *_ = step1(env, X, X)
    assert rew.tolist() == [1.0, -1.0]
    assert obs["grid"][0, S, CH["opponent"], 5, 8]  # hider at offset (0, +3)
    assert obs["grid"][0, H, CH["opponent"], 5, 2]  # seeker at offset (0, -3)


def test_reward_when_hider_is_behind_a_wall() -> None:
    walls = empty_walls(10)
    walls[2:5, 5] = True
    env = make_env(walls, pos=((3, 3), (3, 6)))
    obs, rew, *_ = step1(env, X, X)
    assert rew.tolist() == [-1.0, 1.0]
    assert not obs["grid"][0, :, CH["opponent"]].any()


def test_view_cone_decides_the_reward() -> None:
    kwargs = {"pos": ((3, 3), (3, 6)), "view_angle": 120.0}
    _, rew, *_ = step1(make_env(facing=(Direction.RIGHT, Direction.UP), **kwargs), X, X)
    assert rew.tolist() == [1.0, -1.0]
    _, rew, *_ = step1(make_env(facing=(Direction.LEFT, Direction.UP), **kwargs), X, X)
    assert rew.tolist() == [-1.0, 1.0]


def test_team_reward_with_two_hiders() -> None:
    walls = empty_walls(10)
    walls[1:6, 5] = True
    # Hider 0 hides behind the wall, hider 1 is in plain sight.
    env = make_env(walls, pos=((3, 3), (3, 7), (6, 3)), facing=(0, 0, 0), n_hiders=2)
    _, rew, *_ = step1(env, X, X, X)
    assert rew.tolist() == [1.0, -1.0, -1.0]


def test_rewards_are_zero_sum_in_one_vs_one(pool: MapPool) -> None:
    env = VecHideAndSeek(EnvConfig(), num_envs=32, map_pool=pool, seed=0)
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(200):
        _, rew, *_ = env.step(rng.integers(0, 5, size=(32, 2)))
        assert (rew.sum(axis=1) == 0).all()
        assert np.isin(rew, (-1.0, 0.0, 1.0)).all()


def test_grid_channels_are_consistent(pool: MapPool) -> None:
    cfg = EnvConfig(n_seekers=2, n_hiders=2, view_angle=120.0)
    env = VecHideAndSeek(cfg, num_envs=32, map_pool=pool, seed=0)
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(100):
        obs, _, _, _, info = env.step(rng.integers(0, 5, size=(32, 4)))
        g = obs["grid"].astype(bool)
        visible = g[:, :, CH["visible"]]
        assert not (g[:, :, CH["wall"]] & ~visible).any()
        assert not (g[:, :, CH["teammate"]] & ~visible).any()
        assert not (g[:, :, CH["opponent"]] & ~visible).any()
        # One marked cell per seen agent, in the channel matching its team.
        same_team = env.is_seeker[:, None] == env.is_seeker[None, :]
        sees = info["sees"]
        teammate_count = g[:, :, CH["teammate"]].sum(axis=(2, 3))
        opponent_count = g[:, :, CH["opponent"]].sum(axis=(2, 3))
        assert np.array_equal(teammate_count, (sees & same_team).sum(axis=2))
        assert np.array_equal(opponent_count, (sees & ~same_team).sum(axis=2))
        assert not sees[:, np.arange(4), np.arange(4)].any()


def test_out_of_board_channel() -> None:
    env = make_env(pos=((1, 1), (5, 5)))
    obs, *_ = step1(env, X, X)
    oob = obs["grid"][0, S, CH["out_of_board"]]
    # The window centre is (5, 5); board row/col 0 is at window index 4.
    assert oob[:4].all() and oob[:, :4].all()
    assert not oob[4:, 4:].any()


def test_vector_features() -> None:
    env = make_env(pos=((3, 3), (6, 6)), t=40, max_steps=80)
    obs, *_ = step1(env, R, X)
    v = obs["vector"][0]
    assert v[:, VEC["time_left"]] == pytest.approx([39 / 80, 39 / 80])
    assert v[S, VEC["facing_right"]] == 1.0 and v[S, 2:6].sum() == 1.0
    assert v[:, VEC["is_seeker"]].tolist() == [1.0, 0.0]


# --- episode end -----------------------------------------------------------------------


def test_truncation_and_auto_reset(pool: MapPool) -> None:
    cfg = EnvConfig(max_steps=10, prep_steps=2)
    env = VecHideAndSeek(cfg, num_envs=4, map_pool=pool, seed=0)
    env.reset()
    for k in range(1, 11):
        obs, _, term, trunc, info = env.step(np.zeros((4, 2), dtype=int))
        assert not term.any()
        if k < 10:
            assert not trunc.any() and "final_obs" not in info
            assert (info["t"] == k).all()
    assert trunc.all()
    assert (info["final_info"]["t"] == 10).all()
    assert (info["t"] == 0).all() and (env.state.t == 0).all()
    assert info["final_obs"]["vector"][:, :, VEC["time_left"]] == pytest.approx(0.0)
    assert obs["vector"][:, :, VEC["time_left"]] == pytest.approx(1.0)
    assert obs["vector"][:, :, VEC["is_prep"]] == pytest.approx(1.0)


def test_only_finished_envs_reset(pool: MapPool) -> None:
    env = VecHideAndSeek(EnvConfig(max_steps=10, prep_steps=2), num_envs=4, map_pool=pool, seed=0)
    env.reset()
    env.state.t[:] = [9, 3, 9, 5]
    before = env.state.pos.copy()
    _, _, _, trunc, info = env.step(np.zeros((4, 2), dtype=int))
    assert trunc[:, 0].tolist() == [True, False, True, False]
    assert info["t"].tolist() == [0, 4, 0, 6]
    assert np.array_equal(env.state.pos[[1, 3]], before[[1, 3]])
