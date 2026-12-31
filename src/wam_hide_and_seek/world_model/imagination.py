"""Games played inside the world model instead of the real environment."""

from typing import Protocol

import torch
from torch import nn

from ..envs import EnvConfig, VecHideAndSeek
from ..ppo import Rollout
from .state import BoardState, observe


class Game(Protocol):
    """What imagined games need to know: :class:`~.model.WorldModel` or a test double."""

    cfg: EnvConfig

    def step(self, state: BoardState, actions: torch.Tensor) -> BoardState: ...

    def visible(self, state: BoardState) -> torch.Tensor: ...


@torch.no_grad()
def imagine_rollout(
    game: Game,
    starts: VecHideAndSeek,
    learner: nn.Module,
    opponent: nn.Module,
    learner_is_seeker: bool,
    device: torch.device | str = "cpu",
) -> Rollout:
    """Like :func:`~..ppo.collect_rollout`, but only the first state of each game is real.

    Args:
        game: the world model.
        starts: environment whose ``reset`` provides the first states. It is never stepped.
        learner: policy being trained; plays the seekers if ``learner_is_seeker``.
        opponent: the actual policy of the other team, acting on imagined observations.
        learner_is_seeker: role of the learner.
        device: device of the policies, the world model and the returned rollout.
    """
    cfg = game.cfg
    starts.reset()
    state = BoardState.from_env(starts, device)
    b = starts.num_envs
    is_seeker = torch.arange(cfg.n_agents, device=device) < cfg.n_seekers
    team = is_seeker if learner_is_seeker else ~is_seeker
    n, n_other = b * int(team.sum()), b * int((~team).sum())
    rollout = Rollout.empty(cfg.max_steps, n, starts.grid_shape, starts.vector_size, device)
    memory, memory_other = learner.initial_state(n, device), opponent.initial_state(n_other, device)

    grid, vector, _ = observe(state, game.visible(state), cfg)
    for t in range(cfg.max_steps):
        own_grid, own_vector = grid[:, team].flatten(0, 1), vector[:, team].flatten(0, 1)
        logits, values, memory = learner(own_grid[None], own_vector[None], memory)
        dist = torch.distributions.Categorical(logits=logits[0])
        action = dist.sample()

        other_grid, other_vector = grid[:, ~team].flatten(0, 1), vector[:, ~team].flatten(0, 1)
        logits_other, _, memory_other = opponent(other_grid[None], other_vector[None], memory_other)
        action_other = torch.distributions.Categorical(logits=logits_other[0]).sample()

        actions = torch.zeros(b, cfg.n_agents, dtype=torch.int64, device=device)
        actions[:, team] = action.view(b, -1)
        actions[:, ~team] = action_other.view(b, -1)

        rollout.grid[t] = own_grid
        rollout.vector[t] = own_vector
        rollout.actions[t] = action
        rollout.log_probs[t] = dist.log_prob(action)
        rollout.values[t] = values[0]

        state = game.step(state, actions)
        grid, vector, found = observe(state, game.visible(state), cfg)
        if t >= cfg.prep_steps:
            reward = torch.where(found, 1.0, -1.0) * (1 if learner_is_seeker else -1)
            rollout.rewards[t] = reward[:, None].expand(b, n // b).flatten()
        rollout.active[t] = not learner_is_seeker or t >= cfg.prep_steps
    rollout.dones[-1] = True
    return rollout


def join_rollouts(first: Rollout, second: Rollout) -> Rollout:
    """One rollout with the agents of both. Fields that neither recorded stay ``None``."""
    joined = {}
    for name in Rollout.__dataclass_fields__:
        parts = [getattr(first, name), getattr(second, name)]
        if any(part is not None for part in parts):
            joined[name] = torch.cat(parts, dim=1)
    return Rollout(**joined)
