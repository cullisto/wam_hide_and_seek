import pytest

from wam_hide_and_seek.envs import EnvConfig


def test_defaults_follow_the_experiment_plan() -> None:
    cfg = EnvConfig()
    assert cfg.grid_size == 16
    assert cfg.window_size == 11
    assert cfg.n_agents == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grid_size": 4},
        {"n_seekers": 0},
        {"prep_steps": 80},
        {"prep_steps": -1},
        {"view_radius": 0},
        {"view_angle": 0},
        {"view_angle": 361},
        {"n_obstacles": (5, 2)},
        {"wall_segment_length": (0, 3)},
        {"min_free_ratio": 0},
        {"n_rooms": (0, 2)},
        {"n_rooms": (3, 2)},
        {"min_room_size": 0},
    ],
)
def test_invalid_values_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        EnvConfig(**kwargs)
