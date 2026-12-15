import numpy as np
import pytest

from wam_hide_and_seek.envs import (
    Direction,
    EnvConfig,
    MapPool,
    build_ray_table,
    can_see,
    visible_window,
)
from wam_hide_and_seek.envs.visibility import segment_cells

R = 5
TABLE = build_ray_table(R)


def empty_map(n: int = 16) -> np.ndarray:
    walls = np.zeros((n, n), dtype=bool)
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    return walls


def sees(walls: np.ndarray, src, dst, facing=Direction.UP, table=TABLE) -> bool:
    return bool(
        can_see(
            walls[None],
            np.array([[src]]),
            np.array([[facing]]),
            np.array([[dst]]),
            table,
        )[0, 0, 0]
    )


# --- segment_cells -------------------------------------------------------------


def test_straight_and_diagonal_segments() -> None:
    assert segment_cells(0, 3) == ([(0, 1), (0, 2)], [])
    assert segment_cells(-2, 0) == ([(-1, 0)], [])
    assert segment_cells(0, 1) == ([], [])
    # A pure diagonal passes through corners only.
    assert segment_cells(2, 2) == ([(1, 1)], [((0, 1), (1, 0)), ((1, 2), (2, 1))])


@pytest.mark.parametrize("delta", [(1, 3), (-2, 1), (4, -3), (5, 5), (-1, -4)])
def test_segment_is_symmetric(delta: tuple[int, int]) -> None:
    dy, dx = delta
    fwd_cells, fwd_pairs = segment_cells(dy, dx)
    bwd_cells, bwd_pairs = segment_cells(-dy, -dx)

    def shift(c):
        return (c[0] + dy, c[1] + dx)

    assert {shift(c) for c in bwd_cells} == set(fwd_cells)
    assert {frozenset(map(shift, p)) for p in bwd_pairs} == {frozenset(p) for p in fwd_pairs}


# --- line of sight ---------------------------------------------------------------


def test_open_map_sees_everything_within_radius() -> None:
    walls = empty_map()
    vis = visible_window(walls[None], np.array([[[8, 8]]]), np.array([[Direction.UP]]), TABLE)
    assert np.array_equal(vis[0, 0], TABLE.in_range)
    assert vis[0, 0, R, R]  # own cell
    assert not vis[0, 0, 0, 0]  # window corner is beyond the radius


def test_wall_blocks_cells_behind_it_but_is_itself_visible() -> None:
    walls = empty_map()
    walls[8, 10] = True
    assert sees(walls, (8, 8), (8, 9))
    assert sees(walls, (8, 8), (8, 10))
    assert not sees(walls, (8, 8), (8, 11))
    assert not sees(walls, (8, 8), (8, 13))


def test_diagonal_gap_needs_one_open_side() -> None:
    walls = empty_map()
    walls[7, 8] = True
    assert sees(walls, (8, 8), (7, 7))  # one side open
    walls[8, 7] = True
    assert not sees(walls, (8, 8), (7, 7))  # both sides closed


def test_radius_limit() -> None:
    walls = empty_map(32)
    assert sees(walls, (16, 16), (16, 21))
    assert not sees(walls, (16, 16), (16, 22))  # outside the window
    assert not sees(walls, (16, 16), (20, 20))  # inside the window, beyond the radius


def test_visibility_is_symmetric_on_random_maps() -> None:
    pool = MapPool.generate(EnvConfig(), n_maps=20, seed=1)
    rng = np.random.default_rng(1)
    for walls in pool.walls:
        free = np.argwhere(~walls)
        pts = free[rng.choice(len(free), size=40, replace=False)]
        facing = np.zeros((1, len(pts)), dtype=np.int64)
        m = can_see(walls[None], pts[None], facing, pts[None], TABLE)[0]
        assert np.array_equal(m, m.T)


def naive_visible(walls: np.ndarray, src, radius: int) -> np.ndarray:
    """Reference: check every ray cell by cell on the full map (360 degree view)."""
    n = walls.shape[0]

    def blocks(y: int, x: int) -> bool:
        return not (0 <= y < n and 0 <= x < n) or bool(walls[y, x])

    sy, sx = src
    out = np.zeros((2 * radius + 1,) * 2, dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy * dy + dx * dx > radius * radius:
                continue
            cells, pairs = segment_cells(dy, dx)
            blocked = any(blocks(sy + cy, sx + cx) for cy, cx in cells) or any(
                blocks(sy + ay, sx + ax) and blocks(sy + by, sx + bx)
                for (ay, ax), (by, bx) in pairs
            )
            out[dy + radius, dx + radius] = not blocked
    return out


def test_batched_visibility_matches_naive_reference() -> None:
    pool = MapPool.generate(EnvConfig(), n_maps=10, seed=3)
    rng = np.random.default_rng(3)
    pos = np.stack([rng.permutation(np.argwhere(~w))[:4] for w in pool.walls])  # (B, 4, 2)
    vis = visible_window(pool.walls, pos, np.zeros(pos.shape[:2], dtype=np.int64), TABLE)
    for b in range(len(pool)):
        for i in range(pos.shape[1]):
            assert np.array_equal(vis[b, i], naive_visible(pool.walls[b], pos[b, i], R))


def test_can_see_matches_visible_window() -> None:
    pool = MapPool.generate(EnvConfig(), n_maps=8, seed=2)
    rng = np.random.default_rng(2)
    table = build_ray_table(R, 120.0)
    pos = np.stack([rng.permutation(np.argwhere(~w))[:3] for w in pool.walls])  # (B, 3, 2)
    facing = rng.integers(0, 4, size=pos.shape[:2])
    vis = visible_window(pool.walls, pos, facing, table)  # (B, 3, S, S)
    seen = can_see(pool.walls, pos, facing, pos, table)  # (B, 3, 3)
    for b in range(len(pool)):
        for i in range(3):
            for j in range(3):
                dy, dx = pos[b, j] - pos[b, i]
                expected = abs(dy) <= R and abs(dx) <= R and vis[b, i, dy + R, dx + R]
                assert seen[b, i, j] == expected


def test_out_of_board_cells_are_not_visible() -> None:
    walls = empty_map()
    vis = visible_window(walls[None], np.array([[[1, 1]]]), np.array([[Direction.UP]]), TABLE)
    # Offset (-2, 0) is outside the board, behind the border wall at offset (-1, 0).
    assert vis[0, 0, R - 1, R]
    assert not vis[0, 0, R - 2, R]


# --- view cone -------------------------------------------------------------------


def test_cone_follows_facing() -> None:
    table = build_ray_table(R, 120.0)
    walls = empty_map()
    src = (8, 8)
    assert sees(walls, src, (8, 11), Direction.RIGHT, table)
    assert sees(walls, src, (6, 11), Direction.RIGHT, table)  # ~34 deg off axis
    assert not sees(walls, src, (5, 9), Direction.RIGHT, table)  # ~72 deg off axis
    assert not sees(walls, src, (8, 6), Direction.RIGHT, table)  # behind
    assert sees(walls, src, (8, 6), Direction.LEFT, table)
    assert sees(walls, src, src, Direction.RIGHT, table)  # own cell


def test_full_angle_has_no_cone() -> None:
    assert build_ray_table(R, 360.0).cone.all()
