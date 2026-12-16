"""The PPO algorithm: advantage estimation and policy update."""

import torch
from torch import nn

from .config import PPOConfig
from .rollout import Rollout


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized advantage estimation.

    Args:
        rewards: ``(T, N)``.
        values: ``(T, N)``, value of the observation before each step.
        dones: ``(T, N)`` bool, the episode ended with this step.
        last_value: ``(N,)``, value of the observation after the last step; has no
            effect where ``dones[-1]`` is True.
        gamma: discount factor.
        gae_lambda: GAE lambda.

    Returns:
        ``(advantages, returns)``, both ``(T, N)``, with ``returns = advantages + values``.
    """
    next_values = torch.cat([values[1:], last_value[None]])
    not_done = (~dones).float()
    deltas = rewards + gamma * next_values * not_done - values
    T = deltas.shape[0]
    advantages = torch.zeros_like(deltas)
    gae = 0.0
    for t in reversed(range(T)):
        gae = deltas[t] + gamma * gae_lambda * not_done[t] * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def ppo_update(
    policy: nn.Module,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    cfg: PPOConfig,
) -> dict[str, float]:
    """Run ``cfg.update_epochs`` epochs of minibatch updates on one rollout.

    The policy is recurrent: split minibatches along the agent axis ``N`` and keep the
    time axis whole, starting every sequence from ``policy.initial_state``.

    Returns:
        Scalars to log, e.g. ``policy_loss``, ``value_loss``, ``entropy``, ``approx_kl``.
    """
    raise NotImplementedError("ppo_update")
