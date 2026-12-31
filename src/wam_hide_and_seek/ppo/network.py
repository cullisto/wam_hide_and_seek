"""Recurrent actor-critic network, and a value network that sees the whole board."""

import torch
import torch.nn.functional as F
from torch import nn

from ..envs import BOARD_CHANNELS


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
        c, s, _ = grid_shape  # (5, 11, 11)
        conv1_out = 32
        conv2_out = 64
        flat = conv2_out * ((s + 1) // 2) ** 2
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=conv1_out, kernel_size=3, padding=1)
        # 5 * 11 * 11 -> 32 * 11 * 11
        self.conv2 = nn.Conv2d(
            in_channels=conv1_out, out_channels=conv2_out, kernel_size=3, stride=2, padding=1
        )
        # 32 * 11 * 11 -> 64 * 6 * 6
        self.linear = nn.Linear(in_features=flat + vector_size, out_features=hidden_size)
        # 2304 + 7 -> hidden_size
        self.gru = nn.GRU(hidden_size, hidden_size, 1)
        self.policy_head = nn.Linear(hidden_size, n_actions)
        self.value_head = nn.Linear(hidden_size, 1)

        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)

    def initial_state(self, n: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """Recurrent state at the start of an episode for ``n`` agents."""
        return torch.zeros(1, n, self.gru.hidden_size, device=device)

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
        T, N = grid.shape[:2]
        x = grid.float().flatten(0, 1)  # (T*N, C, S, S)
        h = F.relu(self.conv1(x))  # (T*N, C1, S, S)
        h = F.relu(self.conv2(h))  # (T*N, C2, S', S')
        h = h.reshape(T, N, -1)
        h = torch.cat([h, vector], dim=-1)  # (T, N, flat + F)
        h = F.relu(self.linear(h))  # (T, N, hidden_size)
        y, state = self.gru(h, state)  # (T, N, hidden_size)
        logits = self.policy_head(y)  # (T, N, n_actions)
        values = self.value_head(y).squeeze(-1)  # (T, N)
        return logits, values, state


class CentralCritic(nn.Module):
    """Value of a game for one team, judged from everything on the board.

    Only used in training, to estimate advantages: the policy never gets this input. All
    agents of a team get the same reward, so there is one value per environment.

    The convolutions keep the size of the board and reach far enough to relate walls, boxes
    and agents that are apart. Their output is read at the cells of the agents and summed up
    over the board. The recurrent states of the team's policies add what its agents
    remember and intend.
    """

    def __init__(
        self,
        board_shape: tuple[int, int, int],
        vector_size: int,
        state_size: int,
        hidden_size: int,
        channels: int = 24,
    ) -> None:
        """
        Args:
            board_shape: ``(C, H, W)`` of the board (``env.board_shape``).
            vector_size: number of further features per environment.
            state_size: size of the recurrent states of all learning agents together.
            hidden_size: size of the hidden layer.
            channels: number of channels of every convolution.
        """
        super().__init__()
        self.conv_in = nn.Conv2d(board_shape[0], channels, kernel_size=3, padding=1)
        self.convs = nn.ModuleList(
            nn.Conv2d(channels, channels, kernel_size=3, padding=d, dilation=d)
            for d in (1, 2, 4, 1, 2)
        )
        # mean and max over the board, sum and max over each team's agents
        self.linear = nn.Linear(6 * channels + vector_size + state_size, hidden_size)
        self.value_head = nn.Linear(hidden_size, 1)
        # Where BOARD_CHANNELS holds the agents of each team, one channel per direction.
        self.teams = [
            slice(BOARD_CHANNELS.index(f"{team}_up"), BOARD_CHANNELS.index(f"{team}_left") + 1)
            for team in ("seeker", "hider")
        ]

    def forward(
        self, board: torch.Tensor, vector: torch.Tensor, state: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            board: ``(M, C, H, W)`` uint8 (converted to float here).
            vector: ``(M, vector_size)`` float32.
            state: ``(M, state_size)`` float32.

        Returns:
            Values ``(M,)``.
        """
        x = board.float()
        h = F.relu(self.conv_in(x))  # (M, channels, H, W)
        for conv in self.convs:
            h = h + F.relu(conv(h))
        features = [h.mean(dim=(2, 3)), h.amax(dim=(2, 3))]
        for team in self.teams:
            here = x[:, team].sum(dim=1, keepdim=True)  # (M, 1, H, W), 1 at the team's cells
            features.append((h * here).sum(dim=(2, 3)))
            features.append(h.masked_fill(here == 0, -torch.inf).amax(dim=(2, 3)))
        y = F.relu(self.linear(torch.cat([*features, vector, state], dim=-1)))
        return self.value_head(y).squeeze(-1)
