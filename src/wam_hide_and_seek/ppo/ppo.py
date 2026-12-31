"""The PPO algorithm: advantage estimation and policy update."""

import torch
import torch.nn.functional as F
from torch import nn

from .config import PPOConfig
from .rollout import CriticObs, Rollout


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


def explained_variance(values: torch.Tensor, returns: torch.Tensor) -> float:
    """Share of the variance of ``returns`` that ``values`` predict: 1 is perfect.

    0 is no better than a constant. NaN if all returns are the same.
    """
    return (1 - (returns - values).var() / returns.var()).item()


@torch.no_grad()
def critic_values(critic: nn.Module, obs: CriticObs, num_agents: int) -> torch.Tensor:
    """Values ``(T, N)`` of a rollout with ``N = num_agents``, the same for all teammates."""
    T, B = obs.board.shape[:2]
    inputs = [x.flatten(0, 1).split(8192) for x in (obs.board, obs.vector, obs.state)]
    values = torch.cat([critic(*batch) for batch in zip(*inputs, strict=True)])
    return values.reshape(T, B).repeat_interleave(num_agents // B, dim=1)


def critic_update(
    critic: nn.Module,
    optimizer: torch.optim.Optimizer,
    obs: CriticObs,
    returns: torch.Tensor,
    cfg: PPOConfig,
) -> dict[str, float]:
    """Fit a :class:`~.network.CentralCritic` to the ``(T, N)`` returns of one rollout.

    The critic is not recurrent, so minibatches mix steps of all environments and times.
    """
    T, B = obs.board.shape[:2]
    board, vector, state = (x.flatten(0, 1) for x in (obs.board, obs.vector, obs.state))
    target = returns.reshape(T, B, -1).mean(dim=-1).flatten()  # teammates share their returns

    losses = []
    for _ in range(cfg.critic_epochs):
        perm = torch.randperm(T * B, device=returns.device)
        for idx in perm.chunk(cfg.critic_minibatches):
            loss = F.mse_loss(critic(board[idx], vector[idx], state[idx]), target[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=cfg.max_grad_norm)
            optimizer.step()
            losses.append(loss.detach())
    return {"central_value_loss": torch.stack(losses).mean().item()}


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
    T, N = rollout.actions.shape

    log_policy = []
    log_value = []
    log_entropy = []
    log_approx_kl = []
    for _ in range(cfg.update_epochs):
        perm = torch.randperm(N, device=advantages.device)
        for idx in perm.chunk(cfg.num_minibatches):
            grid = rollout.grid[:, idx]
            actions = rollout.actions[:, idx]
            adv = advantages[:, idx]
            vector = rollout.vector[:, idx]
            old_log_probs = rollout.log_probs[:, idx]
            active = rollout.active[:, idx]
            ret = returns[:, idx]

            state = policy.initial_state(len(idx), advantages.device)
            logits, values, _ = policy(grid, vector, state)
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions)

            adv = (adv - adv[active].mean()) / (adv[active].std() + 1e-8)
            ratio = (new_log_probs - old_log_probs).exp()
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, min=1.0 - cfg.clip_coef, max=1.0 + cfg.clip_coef) * adv
            policy_loss = -torch.min(surr1, surr2)[active].mean()
            value_loss = F.mse_loss(values, ret)
            entropy_loss = -dist.entropy()[active].mean()

            with torch.no_grad():
                approx_kl = ((ratio - 1) - (new_log_probs - old_log_probs))[active].mean()

            total_loss = policy_loss + cfg.value_coef * value_loss + cfg.entropy_coef * entropy_loss

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=cfg.max_grad_norm)
            optimizer.step()

            log_policy.append(policy_loss)
            log_value.append(value_loss)
            log_entropy.append(entropy_loss)
            log_approx_kl.append(approx_kl)

    # Averages over all minibatches of all epochs.
    return {
        "policy_loss": torch.stack(log_policy).mean().item(),
        "value_loss": torch.stack(log_value).mean().item(),
        "entropy": -torch.stack(log_entropy).mean().item(),
        "approx_kl": torch.stack(log_approx_kl).mean().item(),
    }
