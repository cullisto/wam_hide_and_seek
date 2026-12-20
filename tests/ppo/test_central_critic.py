"""Tests of the value network that sees the whole board."""

import dataclasses

import numpy as np
import pytest
import torch

from wam_hide_and_seek.envs import EnvConfig, MapPool, VecHideAndSeek
from wam_hide_and_seek.ppo import (
    ActorCritic,
    CentralCritic,
    PPOConfig,
    collect_rollout,
    compute_gae,
    critic_update,
    critic_values,
    explained_variance,
    ppo_update,
)

B, T, K, HIDDEN = 4, 12, 2, 16
ENV_CFG = EnvConfig(n_seekers=K, n_hiders=K, n_boxes=3, max_steps=T, prep_steps=4)


class RecordingEnv(VecHideAndSeek):
    """Keeps the board behind every observation."""

    def reset(self, seed=None):
        out = super().reset(seed)
        self.boards = [self.board()]
        return out

    def step(self, actions):
        out = super().step(actions)
        self.boards.append(self.board())
        return out


def play(learner_is_seeker: bool, record: bool = True):
    env = RecordingEnv(ENV_CFG, B, map_pool=MapPool.generate(ENV_CFG, 5, seed=0), seed=0)
    torch.manual_seed(0)
    learner, opponent = (
        ActorCritic(env.grid_shape, env.vector_size, env.n_actions, HIDDEN) for _ in range(2)
    )
    r = collect_rollout(env, learner, opponent, learner_is_seeker, record_critic_obs=record)
    return env, learner, r


def make_critic(env: VecHideAndSeek, vector_size: int = 3 + K) -> CentralCritic:
    torch.manual_seed(1)
    return CentralCritic(env.board_shape, vector_size, K * HIDDEN, HIDDEN)


@pytest.mark.parametrize("learner_is_seeker", [True, False])
def test_recorded_inputs_belong_to_the_state_before_the_action(learner_is_seeker: bool) -> None:
    env, learner, r = play(learner_is_seeker)
    obs = r.critic_obs
    assert np.array_equal(obs.board.numpy(), np.stack(env.boards[:T]))
    # The recurrent states are those the learner's value head read.
    states = obs.state.reshape(T, B * K, HIDDEN)
    assert torch.allclose(learner.value_head(states).squeeze(-1), r.values, atol=1e-5)
    assert (obs.vector[:, :, 0] == r.vector[:, ::K, 0]).all()  # is_prep
    assert torch.allclose(obs.vector[:, :, 1], r.vector[:, ::K, 1])  # time_left
    # A hider seen in a state cost the hiders the step that led there.
    found = obs.vector[1:, :, 2] == 1
    assert torch.equal(found, (obs.vector[1:, :, 3:] == 1).any(dim=-1))
    hider_rewards = r.rewards[:-1, ::K] * (-1 if learner_is_seeker else 1)
    after_prep = torch.arange(T - 1) >= ENV_CFG.prep_steps
    assert torch.equal(hider_rewards[after_prep] < 0, found[after_prep])


def test_recording_does_not_change_the_games() -> None:
    _, _, with_critic = play(False)
    _, _, without = play(False, record=False)
    assert without.critic_obs is None
    for field in dataclasses.fields(without):
        if field.name != "critic_obs":
            name = field.name
            assert torch.equal(getattr(with_critic, name), getattr(without, name)), name


def test_critic_relates_agents_to_their_cells() -> None:
    env, _, r = play(False)
    critic = make_critic(env)
    board, vector, state = (
        x.flatten(0, 1) for x in (r.critic_obs.board, r.critic_obs.vector, r.critic_obs.state)
    )
    values = critic(board, vector, state)
    assert values.shape == (T * B,) and values.isfinite().all()
    # Seekers and hiders are told apart.
    swapped = board.clone()
    swapped[:, 1:5], swapped[:, 5:9] = board[:, 5:9], board[:, 1:5]
    assert not torch.allclose(critic(swapped, vector, state), values)


def test_critic_update_fits_returns_and_leaves_the_policy_alone() -> None:
    env, learner, r = play(False)
    critic = make_critic(env)
    cfg = PPOConfig(num_envs=B, critic_epochs=30, critic_minibatches=4)
    values = critic_values(critic, r.critic_obs, B * K)
    assert values.shape == (T, B * K) and not values.requires_grad
    assert torch.equal(values[:, ::K], values[:, 1::K])  # one value per environment
    last_value = torch.zeros(B * K)
    _, returns = compute_gae(r.rewards * 0.1, values, r.dones, last_value, 0.99, 1.0)
    before = {name: w.clone() for name, w in learner.state_dict().items()}
    optimizer = torch.optim.Adam(critic.parameters(), lr=1e-2)
    metrics = critic_update(critic, optimizer, r.critic_obs, returns, cfg)
    assert np.isfinite(metrics["central_value_loss"])
    after = critic_values(critic, r.critic_obs, B * K)
    assert explained_variance(after, returns) > max(0.5, explained_variance(values, returns))
    assert all(torch.equal(w, before[name]) for name, w in learner.state_dict().items())


def test_ppo_update_accepts_central_advantages() -> None:
    env, learner, r = play(True)
    values = critic_values(make_critic(env), r.critic_obs, B * K)
    advantages, returns = compute_gae(
        r.rewards * 0.1, values, r.dones, torch.zeros(B * K), 0.99, 0.95
    )
    cfg = PPOConfig(num_envs=B, num_minibatches=2)
    optimizer = torch.optim.Adam(learner.parameters(), lr=1e-3)
    metrics = ppo_update(learner, optimizer, r, advantages, returns, cfg)
    assert all(np.isfinite(v) for v in metrics.values())


def test_explained_variance() -> None:
    returns = torch.tensor([1.0, 2.0, 4.0])
    assert explained_variance(returns, returns) == pytest.approx(1.0)
    assert explained_variance(torch.zeros(3), returns) == pytest.approx(0.0)


def test_old_configs_have_no_central_critic() -> None:
    old = dataclasses.asdict(PPOConfig())
    for name in ("central_critic", "critic_epochs", "critic_minibatches"):
        del old[name]
    assert PPOConfig(**old) == PPOConfig()
    assert not PPOConfig().central_critic
