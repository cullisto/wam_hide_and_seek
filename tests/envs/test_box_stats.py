"""Tests of the box-use statistics."""

import numpy as np
import pytest

from wam_hide_and_seek.envs import (
    BOX_STATS,
    Action,
    BoxStatsEnv,
    Direction,
    EnvConfig,
    MapPool,
    VecHideAndSeek,
)
from wam_hide_and_seek.envs.box_stats import reachable

U, R, D, L, X = Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT, Action.STAY
G, K = Action.GRAB, Action.LOCK


@pytest.fixture(scope="module")
def pool() -> MapPool:
    return MapPool.generate(EnvConfig(), n_maps=50, seed=0)


def test_reachable_follows_winding_paths() -> None:
    board = [
        "#######",
        "#s#...#",
        "#.#.#.#",
        "#...#.#",
        "#####.#",
        "#..#..#",
        "#######",
    ]
    cells = np.array([list(row) for row in board])
    out = reachable((cells != "#")[None], (cells == "s")[None])[0]
    expected = cells != "#"
    expected[5, 1:3] = False  # the separate room
    assert np.array_equal(out, expected)


def corridor_game(prep_steps: int = 6, max_steps: int = 9) -> BoxStatsEnv:
    """The hider stands in the mouth of a dead end and faces a box outside of it."""
    walls = np.ones((8, 8), dtype=bool)
    walls[1:7, 4:7] = False  # open area
    walls[3, 1:4] = False  # the dead end, opening to the right
    cfg = EnvConfig(grid_size=8, n_boxes=1, prep_steps=prep_steps, max_steps=max_steps)
    env = BoxStatsEnv(cfg, num_envs=1, map_pool=MapPool(walls=walls[None]), seed=0)
    env.reset()
    env.state.pos[0] = [[6, 6], [3, 3]]
    env.state.facing[0] = [Direction.UP, Direction.RIGHT]
    env.state.box_pos[0] = [[3, 4]]
    return env


def play(env: BoxStatsEnv, hider: list[int], seeker: list[int] | None = None) -> dict[str, float]:
    n = env.cfg.max_steps
    hider = hider + [X] * (n - len(hider))
    seeker = (seeker or []) + [X] * (n - len(seeker or []))
    for actions in zip(seeker, hider, strict=True):
        env.step(np.array([actions]))
    return {name: float(values[0]) for name, values in env.episode_stats.items()}


def test_locked_shelter() -> None:
    stats = play(corridor_game(), [G, L, K])
    assert stats == {
        "hider_carry": 1,
        "seeker_carry": 0,
        "locked_prep": 1,
        "locked_end": 1,
        "closed_prep": 1,
        "closed_end": 1,
        "sheltered_prep": 1,
        "sheltered_end": 1,
    }


def test_unlocked_box_closes_off_but_does_not_shelter() -> None:
    stats = play(corridor_game(), [G, L, G])
    assert (stats["closed_prep"], stats["closed_end"]) == (1, 1)
    assert (stats["sheltered_prep"], stats["sheltered_end"], stats["locked_end"]) == (0, 0, 0)


def test_open_game_and_changes_after_prep() -> None:
    stats = play(corridor_game(), [G, R])  # the box is carried away from the mouth
    assert stats["hider_carry"] == 1 and stats["closed_prep"] == 0
    # Closing only after the preparation shows up at the end of the episode.
    stats = play(corridor_game(prep_steps=1), [G, L, K])
    assert (stats["locked_prep"], stats["locked_end"]) == (0, 1)
    assert (stats["sheltered_prep"], stats["sheltered_end"]) == (0, 1)


def test_seeker_carries_are_counted_apart() -> None:
    env = corridor_game(prep_steps=1)
    env.state.pos[0] = [[3, 6], [3, 1]]
    env.state.facing[0] = [Direction.LEFT, Direction.UP]
    env.state.box_pos[0] = [[3, 5]]
    stats = play(env, [], [X, G, D, D, R])  # the last move is blocked by the border
    assert (stats["seeker_carry"], stats["hider_carry"]) == (2, 0)


def test_stats_start_over_with_every_episode() -> None:
    env = corridor_game()
    play(env, [G, L, K])
    env.state.pos[0] = [[6, 6], [1, 4]]
    env.state.box_pos[0] = [[6, 4]]
    stats = play(env, [])
    assert all(value == 0 for value in stats.values())


def test_share_of_hiders() -> None:
    walls = np.ones((8, 8), dtype=bool)
    walls[1:7, 4:7] = False
    walls[3, 1:4] = False
    cfg = EnvConfig(grid_size=8, n_hiders=2, n_boxes=1, prep_steps=1, max_steps=2)
    env = BoxStatsEnv(cfg, num_envs=1, map_pool=MapPool(walls=walls[None]), seed=0)
    env.reset()
    env.state.pos[0] = [[6, 6], [3, 1], [1, 4]]
    env.state.box_pos[0] = [[3, 3]]
    for _ in range(2):
        env.step(np.zeros((1, 3), dtype=int))
    assert env.episode_stats["closed_prep"][0] == env.episode_stats["closed_end"][0] == 0.5


def test_game_is_unchanged(pool: MapPool) -> None:
    cfg = EnvConfig(n_boxes=3, max_steps=30, prep_steps=10)
    plain = VecHideAndSeek(cfg, num_envs=16, map_pool=pool, seed=0)
    stats = BoxStatsEnv(cfg, num_envs=16, map_pool=pool, seed=0)
    assert np.array_equal(plain.reset()[0]["grid"], stats.reset()[0]["grid"])
    rng = np.random.default_rng(0)
    for _ in range(70):
        actions = rng.integers(0, 7, size=(16, 2))
        a, b = plain.step(actions), stats.step(actions)
        assert np.array_equal(a[0]["grid"], b[0]["grid"]) and np.array_equal(a[1], b[1])
    assert set(stats.episode_stats) == set(BOX_STATS)
    assert stats.episode_stats["locked_end"].any() and stats.episode_stats["hider_carry"].any()


def test_needs_boxes_and_a_preparation(pool: MapPool) -> None:
    for cfg in (EnvConfig(), EnvConfig(n_boxes=1, prep_steps=0)):
        with pytest.raises(ValueError):
            BoxStatsEnv(cfg, num_envs=1, map_pool=pool)
