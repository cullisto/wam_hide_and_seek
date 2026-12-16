"""Tests of the match-up evaluation."""

import numpy as np
import pytest
import torch
from torch import nn

from wam_hide_and_seek.envs import N_ACTIONS, Action, EnvConfig, MapPool
from wam_hide_and_seek.evaluation import MatchResult, RandomPolicy, play_match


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
