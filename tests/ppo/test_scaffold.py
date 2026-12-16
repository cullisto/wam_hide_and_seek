"""Tests of the PPO config, rollout storage, observation helper and checkpoints."""

import numpy as np
import pytest
import torch

from wam_hide_and_seek.envs import VECTOR_FEATURES, EnvConfig, MapPool, VecHideAndSeek
from wam_hide_and_seek.ppo import (
    PPOConfig,
    Rollout,
    load_checkpoint,
    save_checkpoint,
    team_obs,
)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_envs": 0},
        {"gamma": 1.1},
        {"latest_prob": -0.1},
        {"reward_scale": 0.0},
        {"num_envs": 2, "num_minibatches": 4},
    ],
)
def test_invalid_config_is_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        PPOConfig(**kwargs)


def test_empty_rollout_shapes() -> None:
    r = Rollout.empty(7, 3, (5, 11, 11), 7)
    assert r.grid.shape == (7, 3, 5, 11, 11) and r.grid.dtype == torch.uint8
    assert r.vector.shape == (7, 3, 7)
    for name in ("actions", "log_probs", "values", "rewards", "dones", "active"):
        assert getattr(r, name).shape == (7, 3)
    assert r.actions.dtype == torch.int64
    assert r.dones.dtype == r.active.dtype == torch.bool


def test_team_obs_selects_and_flattens() -> None:
    cfg = EnvConfig(n_seekers=1, n_hiders=2)
    env = VecHideAndSeek(cfg, 4, map_pool=MapPool.generate(cfg, 5, seed=0), seed=0)
    obs, _ = env.reset()
    grid, vector = team_obs(obs, ~env.is_seeker)
    assert grid.shape == (8, *env.grid_shape) and vector.shape == (8, env.vector_size)
    assert (vector[:, VECTOR_FEATURES.index("is_seeker")] == 0).all()
    # Row b * 2 + i is hider i of environment b.
    assert np.array_equal(grid[2 * 3 + 1].numpy(), obs["grid"][3, 2])


def test_checkpoint_round_trip(tmp_path) -> None:
    path = tmp_path / "run" / "checkpoint.pt"
    save_checkpoint(path, {"iteration": 1, "w": torch.ones(2)})
    save_checkpoint(path, {"iteration": 2, "w": torch.zeros(2)})
    state = load_checkpoint(path)
    assert state["iteration"] == 2 and torch.equal(state["w"], torch.zeros(2))
    assert [p.name for p in path.parent.iterdir()] == ["checkpoint.pt"]
