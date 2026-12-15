"""Experience of one role, collected by playing against a fixed opponent.

``N`` is the number of learning agents: ``num_envs`` times the agents per team.

Things to know about the environment when filling in :func:`collect_rollout`:

* All environments start together and every episode lasts ``max_steps`` steps. A rollout
  of ``T = max_steps`` steps is therefore exactly one episode per environment: the
  recurrent state starts from ``initial_state`` and never needs a reset mid-rollout.
* ``env.step`` resets finished environments itself. After the last step the returned
  observation already belongs to the next episode; the old one is ``info["final_obs"]``.
* The time left is part of the observation and the game really ends at ``max_steps``, so
  the last step can be treated as terminal (no value bootstrap).
* During preparation the environment replaces the seekers' actions with STAY. Whatever
  the policy sampled had no effect, so these steps carry no information for the policy
  loss; :attr:`Rollout.active` marks the steps that do.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..envs import VecHideAndSeek


@dataclass
class Rollout:
    """Time-major training data of ``N`` agents over ``T`` steps."""

    grid: torch.Tensor  # (T, N, C, S, S) uint8, observation before the action
    vector: torch.Tensor  # (T, N, F) float32
    actions: torch.Tensor  # (T, N) int64
    log_probs: torch.Tensor  # (T, N) float32, log-probability when the action was sampled
    values: torch.Tensor  # (T, N) float32
    rewards: torch.Tensor  # (T, N) float32
    dones: torch.Tensor  # (T, N) bool, the episode ended with this step
    active: torch.Tensor  # (T, N) bool, the action had an effect

    @classmethod
    def empty(
        cls,
        num_steps: int,
        num_agents: int,
        grid_shape: tuple[int, int, int],
        vector_size: int,
        device: torch.device | str = "cpu",
    ) -> Rollout:
        """Allocate a zero-filled rollout."""
        shape = (num_steps, num_agents)

        def zeros(*extra: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.zeros(*shape, *extra, dtype=dtype, device=device)

        return cls(
            grid=zeros(*grid_shape, dtype=torch.uint8),
            vector=zeros(vector_size),
            actions=zeros(dtype=torch.int64),
            log_probs=zeros(),
            values=zeros(),
            rewards=zeros(),
            dones=zeros(dtype=torch.bool),
            active=zeros(dtype=torch.bool),
        )


def team_obs(
    obs: dict[str, np.ndarray], team: np.ndarray, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select one team's observations as tensors, with environments and agents flattened.

    Args:
        obs: observation of :class:`VecHideAndSeek`.
        team: ``(A,)`` bool, e.g. ``env.is_seeker`` or ``~env.is_seeker``.
        device: target device.

    Returns:
        ``(grid, vector)`` of shapes ``(N, C, S, S)`` and ``(N, F)``. Agent ``i`` of the
        team in environment ``b`` is row ``b * team.sum() + i``.
    """
    grid, vector = obs["grid"][:, team], obs["vector"][:, team]
    return (
        torch.from_numpy(grid.reshape(-1, *grid.shape[2:])).to(device),
        torch.from_numpy(vector.reshape(-1, vector.shape[-1])).to(device),
    )


def collect_rollout(
    env: VecHideAndSeek,
    learner: nn.Module,
    opponent: nn.Module,
    learner_is_seeker: bool,
    device: torch.device | str = "cpu",
) -> Rollout:
    """Play one episode in every environment and record the learner's experience.

    Args:
        env: batched environment.
        learner: policy being trained; plays the seekers if ``learner_is_seeker``.
        opponent: policy of the other team; its experience is not recorded.
        learner_is_seeker: role of the learner.
        device: device of both policies and of the returned rollout.
    """
    raise NotImplementedError("collect_rollout")
