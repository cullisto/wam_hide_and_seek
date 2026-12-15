import numpy as np

from wam_hide_and_seek.envs import extract_windows


def test_matches_naive_slicing() -> None:
    rng = np.random.default_rng(0)
    grid = rng.random((3, 7, 9)) < 0.5
    pos = np.stack([rng.integers(0, 7, size=(3, 2)), rng.integers(0, 9, size=(3, 2))], axis=-1)
    r = 3
    out = extract_windows(grid, pos, r, fill=True)
    assert out.shape == (3, 2, 7, 7)
    for b in range(3):
        for a in range(2):
            y, x = pos[b, a]
            for i, dy in enumerate(range(-r, r + 1)):
                for j, dx in enumerate(range(-r, r + 1)):
                    yy, xx = y + dy, x + dx
                    inside = 0 <= yy < 7 and 0 <= xx < 9
                    assert out[b, a, i, j] == (grid[b, yy, xx] if inside else True)
