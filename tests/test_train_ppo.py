"""Tests of the training script: logs, checkpoints and resuming."""

import importlib.util
from pathlib import Path

import pytest
import torch

from wam_hide_and_seek.envs import EnvConfig
from wam_hide_and_seek.evaluation import load_run
from wam_hide_and_seek.ppo import PPOConfig, load_checkpoint, save_checkpoint

PATH = Path(__file__).parents[1] / "scripts" / "train_ppo.py"
spec = importlib.util.spec_from_file_location("train_ppo", PATH)
train_ppo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_ppo)

ENV_CFG = EnvConfig(n_seekers=2, n_hiders=1, n_boxes=2, max_steps=10, prep_steps=4, view_radius=3)
STEPS = 2 * 4 * 10  # of one iteration


def config(iterations: int, central_critic: bool) -> PPOConfig:
    return PPOConfig(
        num_envs=4,
        num_minibatches=2,
        total_env_steps=iterations * STEPS,
        hidden_size=8,
        critic_minibatches=4,
        central_critic=central_critic,
    )


def run(run_dir: Path, iterations: int, central_critic: bool, **kwargs) -> dict:
    train_ppo.train(config(iterations, central_critic), ENV_CFG, run_dir, n_maps=5, **kwargs)
    return load_checkpoint(run_dir / "checkpoint.pt")


def test_central_critic_is_trained_saved_and_resumed(tmp_path: Path) -> None:
    first = run(tmp_path, 1, True)
    second = run(tmp_path, 2, True, resume=True)
    assert (first["iteration"], second["iteration"]) == (1, 2)
    for role in ("seeker", "hider"):
        old, new = first["critics"][role], second["critics"][role]
        assert any(not torch.equal(old[name], new[name]) for name in old)
        assert second["critic_optimizers"][role]["state"][0]["step"] == 2 * 2 * 4
    _, policies = load_run(tmp_path)  # evaluation needs the policies only
    assert set(policies) == {"seeker", "hider"}
    with pytest.raises(ValueError, match="other settings"):
        run(tmp_path, 3, False, resume=True)


def test_checkpoints_without_the_new_settings_can_be_resumed(tmp_path: Path) -> None:
    state = run(tmp_path, 1, False)
    assert "critics" not in state
    for name in ("central_critic", "critic_epochs", "critic_minibatches"):
        del state["cfg"][name]
    save_checkpoint(tmp_path / "checkpoint.pt", state)
    cfg = PPOConfig(num_envs=4, num_minibatches=2, total_env_steps=2 * STEPS, hidden_size=8)
    train_ppo.train(cfg, ENV_CFG, tmp_path, n_maps=5, resume=True)
    assert load_checkpoint(tmp_path / "checkpoint.pt")["iteration"] == 2
