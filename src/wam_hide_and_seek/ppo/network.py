"""Recurrent actor-critic network."""

import torch
from torch import nn


class ActorCritic(nn.Module):
    """CNN + GRU policy and value network for one role (seeker or hider).

    Inputs are time-major sequences, so the same ``forward`` serves acting (``T = 1``)
    and training (``T`` = episode length).
    """

    def __init__(
        self, grid_shape: tuple[int, int, int], vector_size: int, n_actions: int, hidden_size: int
    ) -> None:
        """
        Args:
            grid_shape: ``(C, S, S)`` of the egocentric grid (``env.grid_shape``).
            vector_size: number of vector features ``F`` (``env.vector_size``).
            n_actions: number of actions.
            hidden_size: size of the recurrent state.
        """
        super().__init__()
        # TODO: build the layers.
        raise NotImplementedError("ActorCritic.__init__")

    def initial_state(self, n: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """Recurrent state at the start of an episode for ``n`` agents."""
        raise NotImplementedError("ActorCritic.initial_state")

    def forward(
        self, grid: torch.Tensor, vector: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            grid: ``(T, N, C, S, S)`` uint8 (convert to float here).
            vector: ``(T, N, F)`` float32.
            state: recurrent state before the first step.

        Returns:
            ``(logits, values, state)``: ``(T, N, n_actions)``, ``(T, N)`` and the
            recurrent state after the last step.
        """
        raise NotImplementedError("ActorCritic.forward")
