import imageio.v2 as imageio
import numpy as np
import pytest

from wam_hide_and_seek.envs import (
    Direction,
    EnvConfig,
    HideAndSeekParallelEnv,
    MapPool,
    StepResult,
    extract_windows,
    render_frame,
    render_timeline,
    save_video,
)
from wam_hide_and_seek.envs.render import (
    BAR_HEIGHT,
    EMPTY_BAR,
    FOUND_RING,
    GREY,
    HIDER,
    SEEKER,
    WALL,
    windows_to_board,
)

CELL = 24


def center(img: np.ndarray, y: int, x: int) -> list[int]:
    return img[y * CELL + CELL // 2, x * CELL + CELL // 2].tolist()


def test_windows_to_board_inverts_extract_windows() -> None:
    rng = np.random.default_rng(0)
    board = rng.random((1, 9, 9)) < 0.5
    pos = np.array([[0, 0], [4, 7], [8, 3]])
    windows = extract_windows(board, pos[None], 3, fill=True)[0]
    out = windows_to_board(windows, pos, 9)
    for i, (y, x) in enumerate(pos):
        covered = np.zeros((9, 9), dtype=bool)
        covered[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = True
        assert np.array_equal(out[i], board[0] & covered)


def draw(seeker_sees_hider: bool, seeker_blind: bool = False) -> np.ndarray:
    walls = np.zeros((8, 8), dtype=bool)
    walls[0] = walls[-1] = walls[:, 0] = walls[:, -1] = True
    pos = np.array([[3, 3], [3, 5]])
    visible = np.zeros((2, 11, 11), dtype=np.uint8)
    visible[:, 5, 5] = 1  # own cells
    if seeker_blind:
        visible[0] = 0
    elif seeker_sees_hider:
        visible[0, 5, 7] = 1  # offset (0, +2)
    facing = np.array([Direction.RIGHT, Direction.UP])
    return render_frame(walls, pos, facing, np.array([True, False]), visible, cell=CELL)


def test_frame_shows_walls_agents_and_found_ring() -> None:
    img = draw(seeker_sees_hider=True)
    assert img.shape == (8 * CELL, 8 * CELL, 3) and img.dtype == np.uint8
    assert center(img, 0, 0) == WALL.astype(int).tolist()
    assert center(img, 3, 3) == SEEKER.astype(int).tolist()
    assert center(img, 3, 5) == HIDER.astype(int).tolist()
    # Just inside the cell's bottom edge: the yellow ring around the disc.
    ring = img[3 * CELL + CELL - 2, 5 * CELL + CELL // 2].tolist()
    assert ring == FOUND_RING.astype(int).tolist()
    hidden = draw(seeker_sees_hider=False)[3 * CELL + CELL - 2, 5 * CELL + CELL // 2].tolist()
    assert hidden != ring


def test_blind_seeker_is_greyed_out() -> None:
    expected = SEEKER * 0.4 + GREY * 0.6
    img = draw(seeker_sees_hider=False, seeker_blind=True)
    assert np.allclose(center(img, 3, 3), expected, atol=1)


def test_timeline_colors() -> None:
    history = [StepResult.PREP, StepResult.HIDDEN, StepResult.FOUND]
    bar = render_timeline(history, max_steps=4, width=40)
    assert bar.shape == (BAR_HEIGHT, 40, 3)
    mid = bar[BAR_HEIGHT // 2]
    expected = [GREY, HIDER, SEEKER, EMPTY_BAR]
    for k, color in enumerate(expected):
        assert mid[k * 10 + 5].tolist() == np.rint(color).astype(int).tolist()


@pytest.fixture(scope="module")
def pool() -> MapPool:
    return MapPool.generate(EnvConfig(), n_maps=20, seed=0)


def test_env_render(pool: MapPool) -> None:
    cfg = EnvConfig(max_steps=6, prep_steps=2)
    env = HideAndSeekParallelEnv(cfg, map_pool=pool, render_mode="rgb_array")
    with pytest.raises(RuntimeError):
        env.render()
    env.reset(seed=0)
    assert env.render().shape == (BAR_HEIGHT + 16 * CELL, 16 * CELL, 3)
    results = []
    while env.agents:
        _, rewards, *_ = env.step(dict.fromkeys(env.agents, 0))
        results.append(rewards["seeker_0"])
        assert np.array_equal(env.render(), env.render())
    # The timeline follows the seeker's reward: 0 = prep, -1 = hidden, +1 = found.
    expected = {0.0: StepResult.PREP, -1.0: StepResult.HIDDEN, 1.0: StepResult.FOUND}
    assert env._history == [expected[r] for r in results]
    assert results[:2] == [0.0, 0.0] and 0.0 not in results[2:]


def test_render_mode_is_checked(pool: MapPool) -> None:
    with pytest.raises(ValueError):
        HideAndSeekParallelEnv(map_pool=pool, render_mode="human")
    env = HideAndSeekParallelEnv(map_pool=pool)
    env.reset()
    with pytest.raises(RuntimeError):
        env.render()


@pytest.mark.parametrize("suffix", [".mp4", ".gif"])
def test_save_video(tmp_path, suffix: str) -> None:
    frames = [np.full((32, 48, 3), v, dtype=np.uint8) for v in (0, 100, 200)]
    path = save_video(tmp_path / "sub" / f"clip{suffix}", frames, fps=5)
    # The ffmpeg reader reports an infinite length, so list(reader) fails.
    read = [frame for frame in imageio.get_reader(path)]
    assert len(read) == 3
    assert read[0].shape[:2] == (32, 48)


def test_save_video_rejects_unknown_format(tmp_path) -> None:
    with pytest.raises(ValueError):
        save_video(tmp_path / "clip.avi", [np.zeros((4, 4, 3), dtype=np.uint8)])
