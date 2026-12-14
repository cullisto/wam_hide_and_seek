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
