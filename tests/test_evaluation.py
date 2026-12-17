"""Tests of loading, matching and recording policies."""

import dataclasses

import numpy as np
import pytest
import torch
from torch import nn

from wam_hide_and_seek.envs import BOX_STATS, N_ACTIONS, Action, EnvConfig, MapPool
from wam_hide_and_seek.evaluation import (
    MatchResult,
    RandomPolicy,
    load_run,
    play_match,
    record_episode,
)
from wam_hide_and_seek.ppo import ActorCritic, PPOConfig, save_checkpoint


class Constant(RandomPolicy):
    """Always takes the same action."""

    def __init__(self, action: Action) -> None:
        super().__init__()
        self.action = action

    def forward(self, grid, vector, state):
        logits, values, state = super().forward(grid, vector, state)
        logits[...] = -1e9
        logits[..., self.action] = 0.0
        return logits, values, state


def play(seeker: nn.Module, hider: nn.Module, seed: int = 0, **cfg) -> MatchResult:
    env_cfg = EnvConfig(**cfg)
    pool = MapPool.generate(env_cfg, 5, seed=0)
    return play_match(seeker, hider, env_cfg, pool, episodes=32, seed=seed)


def test_metrics() -> None:
    # Seen in 60, 30, 15 and 0 of 60 steps: a win, a draw and two losses.
    r = MatchResult(np.array([60.0, 0.0, -30.0, -60.0]), chase_steps=60)
    assert r.seeker_win_rate == pytest.approx(1.5 / 4)
    assert r.seen_rate == pytest.approx((60 + 30 + 15 + 0) / 240)
    assert r.mean_return == pytest.approx(-7.5)
    assert r.return_stderr == pytest.approx(np.std([60, 0, -30, -60], ddof=1) / 2)


def test_random_policy_is_uniform() -> None:
    policy = RandomPolicy()
    grid, vector = torch.zeros(2, 3, 5, 11, 11, dtype=torch.uint8), torch.zeros(2, 3, 7)
    logits, values, _ = policy(grid, vector, policy.initial_state(3))
    assert torch.allclose(logits.softmax(-1), torch.full((2, 3, N_ACTIONS), 1 / N_ACTIONS))
    assert values.shape == (2, 3)


def test_same_seed_gives_same_result_and_keeps_torch_rng() -> None:
    torch.manual_seed(7)
    before = torch.get_rng_state()
    a, b = play(RandomPolicy(), RandomPolicy()), play(RandomPolicy(), RandomPolicy())
    assert torch.equal(torch.get_rng_state(), before)
    assert np.array_equal(a.seeker_returns, b.seeker_returns)
    other = play(RandomPolicy(), RandomPolicy(), seed=1)
    assert not np.array_equal(a.seeker_returns, other.seeker_returns)


def test_matches_start_from_the_same_positions() -> None:
    # Nobody moves, so an episode is all seen or all unseen, whichever the policies are.
    stay = play(Constant(Action.STAY), Constant(Action.STAY))
    assert set(np.abs(stay.seeker_returns)) == {60.0}
    # A huge view with no limit on distance only adds episodes in which the hider is seen.
    wide = play(Constant(Action.STAY), Constant(Action.STAY), view_radius=15)
    assert (wide.seeker_returns >= stay.seeker_returns).all()
    assert wide.seen_rate > stay.seen_rate


def test_teams_are_counted_once_per_episode() -> None:
    r = play(RandomPolicy(), RandomPolicy(), n_seekers=2, n_hiders=3)
    assert r.seeker_returns.shape == (32,)
    assert np.abs(r.seeker_returns).max() <= 60


def test_load_run_names_policies_by_training_steps(tmp_path) -> None:
    cfg = PPOConfig(num_envs=100, snapshot_interval=10, pool_size=3, hidden_size=8)
    env_cfg = EnvConfig(max_steps=50)  # 2 roles * 100 envs * 50 steps = 0.01M per iteration

    def weights(value: float) -> dict[str, torch.Tensor]:
        policy = ActorCritic((5, 11, 11), 7, N_ACTIONS, 8)
        return {k: torch.full_like(v, value) for k, v in policy.state_dict().items()}

    # After 57 iterations the pool holds the snapshots of iterations 30, 40 and 50.
    save_checkpoint(
        tmp_path / "run" / "checkpoint.pt",
        {
            "iteration": 57,
            "policies": {role: weights(57) for role in ("seeker", "hider")},
            "pools": {role: [weights(i) for i in (30, 40, 50)] for role in ("seeker", "hider")},
            "cfg": dataclasses.asdict(cfg),
            "env_cfg": dataclasses.asdict(env_cfg),
        },
    )
    loaded_cfg, policies = load_run(tmp_path / "run", snapshots=2)
    assert loaded_cfg == env_cfg
    for role in ("seeker", "hider"):
        values = {name: p.value_head.bias.item() for name, p in policies[role].items()}
        assert values == {"run@0.30M": 30, "run@0.50M": 50, "run": 57}
    assert list(load_run(tmp_path / "run")[1]["seeker"]) == ["run"]


def test_random_policies_play_with_boxes() -> None:
    cfg = EnvConfig(n_boxes=2)
    pool = MapPool.generate(cfg, 5, seed=0)
    policy = RandomPolicy(cfg.n_actions)
    result = play_match(policy, policy, cfg, pool, episodes=64)
    assert result.seeker_returns.shape == (64,)
    assert set(result.box_stats) == set(BOX_STATS) and result.box_stats["hider_carry"] > 0
    assert play(RandomPolicy(), RandomPolicy()).box_stats == {}
    frames, _ = record_episode(policy, policy, cfg, pool)
    assert len(frames) == cfg.max_steps + 1


def test_record_episode() -> None:
    cfg = EnvConfig(n_seekers=1, n_hiders=2, max_steps=12, prep_steps=4)
    pool = MapPool.generate(cfg, 5, seed=0)
    frames, ret = record_episode(RandomPolicy(), RandomPolicy(), cfg, pool, seed=3)
    again, ret_again = record_episode(RandomPolicy(), RandomPolicy(), cfg, pool, seed=3)
    assert len(frames) == cfg.max_steps + 1
    assert ret == ret_again and np.array_equal(frames, again)
    assert abs(ret) <= cfg.max_steps - cfg.prep_steps
    # Other policies start from the same map and positions with the same seed.
    stay = Constant(Action.STAY)
    still, _ = record_episode(stay, stay, cfg, pool, seed=3)
    assert np.array_equal(still[0], frames[0])
    assert not np.array_equal(still[-1], frames[-1])
