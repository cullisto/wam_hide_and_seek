"""Checks for the hand-written PPO algorithm.

While a function still raises ``NotImplementedError`` its tests are reported as xfailed.
Once it is implemented they run for real: XPASS means correct, a failure is a bug. Remove
the ``todo`` marks when everything passes.
"""

import numpy as np
import pytest
import torch
from torch import nn

from wam_hide_and_seek.envs import N_ACTIONS, EnvConfig, MapPool, VecHideAndSeek
from wam_hide_and_seek.ppo import (
    ActorCritic,
    OpponentPool,
    PPOConfig,
    Rollout,
    collect_rollout,
    compute_gae,
    ppo_update,
)

todo = pytest.mark.xfail(raises=NotImplementedError, reason="not implemented yet")

GRID, VEC = (5, 11, 11), 7


def make_policy(seed: int = 0) -> ActorCritic:
    torch.manual_seed(seed)
    return ActorCritic(GRID, VEC, N_ACTIONS, hidden_size=32)


def random_obs(t: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    grid = torch.randint(0, 2, (t, n, *GRID), dtype=torch.uint8, generator=g)
    return grid, torch.rand(t, n, VEC, generator=g)


# --- compute_gae -------------------------------------------------------------------

REWARDS = torch.tensor([[1.0], [2.0], [3.0]])
VALUES = torch.tensor([[0.5], [1.0], [1.5]])


@todo
@pytest.mark.parametrize(
    ("dones", "expected"),
    [
        # deltas 1.4, 2.35, 3.3, discounted by gamma * lambda = 0.72
        ([False, False, False], [4.80272, 4.726, 3.3]),
        # an episode ends after step 1: nothing flows back across the boundary
        ([False, True, False], [2.12, 1.0, 3.3]),
        # the last step is terminal: last_value is ignored
        ([False, False, True], [3.86960, 3.43, 1.5]),
    ],
)
def test_gae_matches_hand_calculation(dones: list[bool], expected: list[float]) -> None:
    adv, ret = compute_gae(
        REWARDS, VALUES, torch.tensor(dones)[:, None], torch.tensor([2.0]), 0.9, 0.8
    )
    assert adv[:, 0].tolist() == pytest.approx(expected, abs=1e-4)
    assert torch.allclose(ret, adv + VALUES)


# --- ActorCritic -------------------------------------------------------------------


@todo
def test_network_shapes() -> None:
    policy = make_policy()
    grid, vector = random_obs(4, 3)
    logits, values, _ = policy(grid, vector, policy.initial_state(3))
    assert logits.shape == (4, 3, N_ACTIONS)
    assert values.shape == (4, 3)


@todo
def test_network_step_by_step_equals_whole_sequence() -> None:
    policy = make_policy()
    grid, vector = random_obs(4, 3)
    logits, values, _ = policy(grid, vector, policy.initial_state(3))
    state = policy.initial_state(3)
    for t in range(4):
        step_logits, step_values, state = policy(grid[t : t + 1], vector[t : t + 1], state)
        assert torch.allclose(step_logits[0], logits[t], atol=1e-5)
        assert torch.allclose(step_values[0], values[t], atol=1e-5)


# --- collect_rollout -----------------------------------------------------------------


@todo
@pytest.mark.parametrize("learner_is_seeker", [True, False])
def test_collect_rollout(learner_is_seeker: bool) -> None:
    cfg = EnvConfig(max_steps=12, prep_steps=4)
    env = VecHideAndSeek(cfg, 6, map_pool=MapPool.generate(cfg, 5, seed=0), seed=0)
    learner, opponent = make_policy(0), make_policy(1)
    r = collect_rollout(env, learner, opponent, learner_is_seeker)
    assert r.actions.shape == (12, 6)
    assert (r.vector[..., 6] == float(learner_is_seeker)).all()  # is_seeker
    assert torch.allclose(r.vector[:, 0, 1], 1 - torch.arange(12) / 12)  # time_left
    assert (r.rewards[:4] == 0).all() and (r.rewards[4:].abs() == 1).all()
    assert r.dones[-1].all() and not r.dones[:-1].any()
    # Only a seeker's preparation steps are inactive.
    assert (r.active[:4] == (not learner_is_seeker)).all() and r.active[4:].all()
    # The stored statistics are those of the learner on the stored observations.
    logits, values, _ = learner(r.grid, r.vector, learner.initial_state(6))
    log_probs = torch.distributions.Categorical(logits=logits).log_prob(r.actions)
    assert torch.allclose(log_probs, r.log_probs, atol=1e-5)
    assert torch.allclose(values, r.values, atol=1e-5)
    assert not r.log_probs.requires_grad and not r.values.requires_grad


# --- ppo_update ----------------------------------------------------------------------


@todo
def test_update_favours_actions_with_positive_advantage() -> None:
    policy = make_policy()
    t, n = 5, 64
    grid, vector = random_obs(t, n)
    with torch.no_grad():
        logits, values, _ = policy(grid, vector, policy.initial_state(n))
        dist = torch.distributions.Categorical(logits=logits)
        before = dist.probs[..., 2].mean().item()
        actions = torch.randint(0, N_ACTIONS, (t, n))
    r = Rollout.empty(t, n, GRID, VEC)
    r.grid, r.vector, r.actions, r.values = grid, vector, actions, values
    r.log_probs = dist.log_prob(actions)
    r.dones[-1] = True
    r.active[:] = True
    advantages = torch.where(actions == 2, 1.0, -1.0)

    cfg = PPOConfig(num_envs=n, learning_rate=1e-3, entropy_coef=0.0)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate)
    metrics = ppo_update(policy, optimizer, r, advantages, advantages + values, cfg)
    assert all(np.isfinite(v) for v in metrics.values())
    with torch.no_grad():
        logits, _, _ = policy(grid, vector, policy.initial_state(n))
    assert logits.softmax(-1)[..., 2].mean().item() > before


# --- OpponentPool ----------------------------------------------------------------------


@todo
def test_pool_returns_latest_or_snapshot() -> None:
    rng = np.random.default_rng(0)
    latest = nn.Linear(2, 2)
    pool = OpponentPool(max_size=3, latest_prob=0.0)
    assert pool.sample(latest, rng) is latest  # empty pool
    old = latest.weight.detach().clone()
    pool.add(latest)
    with torch.no_grad():
        latest.weight += 1.0  # training goes on; the snapshot must not follow
    opponent = pool.sample(latest, rng)
    assert opponent is not latest
    assert torch.equal(opponent.weight, old)
    assert torch.equal(latest.weight, old + 1.0)

    pool.latest_prob = 1.0
    assert pool.sample(latest, rng) is latest


@todo
def test_pool_size_is_limited() -> None:
    pool = OpponentPool(max_size=3, latest_prob=0.5)
    for _ in range(5):
        pool.add(nn.Linear(2, 2))
    assert len(pool.snapshots) == 3
