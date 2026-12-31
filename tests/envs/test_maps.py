import numpy as np
import pytest

from wam_hide_and_seek.envs import EnvConfig, MapPool, format_map, generate_map
from wam_hide_and_seek.envs.maps import is_connected, largest_component


@pytest.fixture(scope="module")
def pool() -> MapPool:
    return MapPool.generate(EnvConfig(), n_maps=200, seed=0)


def test_border_is_wall(pool: MapPool) -> None:
    w = pool.walls
    assert w[:, 0, :].all() and w[:, -1, :].all()
    assert w[:, :, 0].all() and w[:, :, -1].all()


def test_free_cells_are_connected_and_large_enough(pool: MapPool) -> None:
    cfg = EnvConfig()
    min_free = cfg.min_free_ratio * (cfg.grid_size - 2) ** 2
    for walls in pool.walls:
        assert is_connected(~walls), format_map(walls)
        assert (~walls).sum() >= min_free


def test_maps_vary_and_contain_interior_walls(pool: MapPool) -> None:
    assert len({w.tobytes() for w in pool.walls}) == len(pool)
    interior = pool.walls[:, 1:-1, 1:-1]
    assert interior.any(axis=(1, 2)).all()


def test_same_seed_gives_same_pool() -> None:
    cfg = EnvConfig()
    a = MapPool.generate(cfg, n_maps=5, seed=123)
    b = MapPool.generate(cfg, n_maps=5, seed=123)
    c = MapPool.generate(cfg, n_maps=5, seed=124)
    assert np.array_equal(a.walls, b.walls)
    assert not np.array_equal(a.walls, c.walls)


def test_pool_is_read_only_and_samples_valid_indices(pool: MapPool) -> None:
    with pytest.raises(ValueError):
        pool.walls[0, 1, 1] = True
    idx = pool.sample(np.random.default_rng(0), size=1000)
    assert idx.shape == (1000,)
    assert idx.min() >= 0 and idx.max() < len(pool)


def test_largest_component_drops_enclosed_pockets() -> None:
    free = np.array(
        [
            [1, 1, 0, 1],
            [1, 1, 0, 0],
            [0, 0, 0, 1],
        ],
        dtype=bool,
    )
    expected = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=bool,
    )
    assert np.array_equal(largest_component(free), expected)
    assert not is_connected(free)


def test_generation_fails_loudly_when_impossible() -> None:
    cfg = EnvConfig(min_free_ratio=1.0, n_obstacles=(1, 1), map_max_retries=3)
    with pytest.raises(RuntimeError):
        generate_map(cfg, np.random.default_rng(0))


def doors_of(walls: np.ndarray) -> np.ndarray:
    """Free cells between two walls; without obstacles these are exactly the doors."""
    up, down, left, right = walls[:-2, 1:-1], walls[2:, 1:-1], walls[1:-1, :-2], walls[1:-1, 2:]
    doors = np.zeros_like(walls)
    doors[1:-1, 1:-1] = ~walls[1:-1, 1:-1] & ((up & down) | (left & right))
    return doors


def count_components(free: np.ndarray) -> int:
    free, count = free.copy(), 0
    while free.any():
        free &= ~largest_component(free)
        count += 1
    return count


@pytest.mark.parametrize("n_rooms", [1, 2, 3, 4])
def test_rooms_are_joined_by_one_door_per_wall(n_rooms: int) -> None:
    cfg = EnvConfig(n_rooms=(n_rooms, n_rooms), n_obstacles=(0, 0))
    for walls in MapPool.generate(cfg, n_maps=50, seed=0).walls:
        doors = doors_of(walls)
        assert is_connected(~walls), format_map(walls)
        assert doors.sum() == n_rooms - 1, format_map(walls)
        assert count_components(~walls & ~doors) == n_rooms, format_map(walls)


def test_number_of_rooms_varies_and_stops_when_the_board_is_full() -> None:
    def counts(**kwargs) -> set[int]:
        pool = MapPool.generate(EnvConfig(n_obstacles=(0, 0), **kwargs), n_maps=100, seed=0)
        return {int(doors_of(w).sum()) + 1 for w in pool.walls}

    assert counts(n_rooms=(1, 4)) == {1, 2, 3, 4}
    assert counts(n_rooms=(9, 9), min_room_size=6) <= {2, 3, 4}


def test_obstacles_never_cut_rooms_off() -> None:
    cfg = EnvConfig(n_rooms=(4, 4), n_obstacles=(10, 10))
    bare = MapPool.generate(EnvConfig(n_rooms=(4, 4), n_obstacles=(0, 0)), n_maps=50, seed=0)
    pool = MapPool.generate(cfg, n_maps=50, seed=0)
    assert all(is_connected(~walls) for walls in pool.walls)
    assert pool.walls.sum() > bare.walls.sum()
