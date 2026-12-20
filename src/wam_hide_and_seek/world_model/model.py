"""The world model: how the board changes, and what each agent sees.

Two networks, both trained only on recorded games:

* :class:`Dynamics` reads the whole board and the actions of all agents and predicts, for
  every agent and every box, how it changes in one step.
* :class:`View` reads the blocking cells around one agent and predicts which it sees.

Everything the policies get in an imagined game follows from these predictions. What is not
learned: the clock, that seekers are blind during the preparation, and that being found
means that a hider stands in a cell some seeker sees.

The model sees the whole board, which no agent does. It only plays the role of the game
during training; the policies get nothing but the imagined observation of each agent.
"""

import torch
import torch.nn.functional as F
from torch import nn

from ..envs import EnvConfig
from ..envs.actions import ACTION_DELTAS, Action
from .state import BoardState, blind, blocking_windows, check_supported, front_cells, put

# Displacements an agent or a box can have in one step: (dy, dx) of STAY, UP, ..., LEFT.
MOVES = ACTION_DELTAS[: Action.LEFT + 1]
AGENT_PARTS = (len(MOVES), 4, 2)  # displacement, facing, holding
BOX_PARTS = (len(MOVES), 2)  # displacement, locked


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class Dynamics(nn.Module):
    """CNN over the board that keeps its resolution, read out where the agents and boxes are."""

    def __init__(self, cfg: EnvConfig, channels: int, blocks: int) -> None:
        super().__init__()
        self.cfg = cfg
        # walls, box, locked, held, prep, is seeker, is hider, holding, facing, action
        self.stem = nn.Conv2d(8 + 4 + cfg.n_actions, channels, 3, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))
        self.agent_head, self.box_head = (
            nn.Sequential(
                nn.ReLU(), nn.Linear(channels, channels), nn.ReLU(), nn.Linear(channels, sum(parts))
            )
            for parts in (AGENT_PARTS, BOX_PARTS)
        )

    def planes(self, state: BoardState, actions: torch.Tensor) -> torch.Tensor:
        """``(B, C, H, W)`` float input."""
        shape = state.walls.shape
        b, h, w = shape
        seeker = torch.arange(self.cfg.n_agents, device=actions.device) < self.cfg.n_seekers
        box = torch.ones_like(state.box_locked)
        board = torch.stack(
            [
                state.walls,
                put(shape, state.box_pos, box),
                put(shape, state.box_pos, state.box_locked),
                put(shape, front_cells(state), state.holding),
                (state.t < self.cfg.prep_steps)[:, None, None].expand(shape),
            ],
            dim=1,
        )
        features = torch.cat(
            [
                seeker.expand(b, -1)[..., None],
                ~seeker.expand(b, -1)[..., None],
                state.holding[..., None],
                F.one_hot(state.facing, 4),
                F.one_hot(actions, self.cfg.n_actions),
            ],
            dim=-1,
        ).float()  # (B, A, C')
        index = (state.pos[..., 0] * w + state.pos[..., 1])[..., None].expand_as(features)
        agents = torch.zeros(b, h * w, features.shape[-1], device=actions.device)
        agents.scatter_add_(1, index, features)
        return torch.cat([board.float(), agents.transpose(1, 2).view(b, -1, h, w)], dim=1)

    def forward(
        self, state: BoardState, actions: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Logits of the parts of every agent and of every box (see ``AGENT_PARTS``)."""
        h = self.blocks(self.stem(self.planes(state, actions)))
        rows = torch.arange(len(h), device=h.device)[:, None]
        agents = h[rows, :, state.pos[..., 0], state.pos[..., 1]]  # (B, A, C)
        boxes = h[rows, :, state.box_pos[..., 0], state.box_pos[..., 1]]
        return (
            self.agent_head(agents).split(AGENT_PARTS, dim=-1),
            self.box_head(boxes).split(BOX_PARTS, dim=-1),
        )


class View(nn.Module):
    """MLP from the blocking cells of a window to the visible ones.

    The window is turned so that the agent always looks up, which leaves one case to learn
    instead of four.
    """

    def __init__(self, window_size: int, hidden: int) -> None:
        super().__init__()
        cells = window_size**2
        numbers = torch.arange(cells).view(window_size, window_size)
        # Facing UP, RIGHT, DOWN, LEFT: turn the window 0, 1, 2, 3 quarters counterclockwise.
        turn = torch.stack([torch.rot90(numbers, k).flatten() for k in range(4)])
        self.register_buffer("turn", turn, persistent=False)
        self.register_buffer("turn_back", turn.argsort(dim=1), persistent=False)
        self.layers = nn.Sequential(
            nn.Linear(cells, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, cells),
        )  # fmt: skip

    def forward(self, blocking: torch.Tensor, facing: torch.Tensor) -> torch.Tensor:
        """Logits ``(N, S, S)`` for ``blocking`` ``(N, S, S)`` bool and ``facing`` ``(N,)``."""
        flat = blocking.flatten(1).gather(1, self.turn[facing]).float()
        return self.layers(flat).gather(1, self.turn_back[facing]).view_as(blocking)


class WorldModel(nn.Module):
    """Both networks, with the interface that :mod:`.imagination` plays games with."""

    def __init__(
        self, cfg: EnvConfig, channels: int = 64, blocks: int = 4, view_hidden: int = 1024
    ) -> None:
        check_supported(cfg)
        super().__init__()
        self.cfg = cfg
        self.sizes = {"channels": channels, "blocks": blocks, "view_hidden": view_hidden}
        self.dynamics = Dynamics(cfg, channels, blocks)
        self.view = View(cfg.window_size, view_hidden)
        self.register_buffer("moves", torch.as_tensor(MOVES), persistent=False)

    @torch.no_grad()
    def step(self, state: BoardState, actions: torch.Tensor) -> BoardState:
        """The most likely next state for the actions ``(B, A)`` of all agents."""
        (move, facing, holding), (box_move, locked) = self.dynamics(state, actions)
        last = self.cfg.grid_size - 2  # a wrong prediction must not leave the board
        return BoardState(
            walls=state.walls,
            pos=(state.pos + self.moves[move.argmax(-1)]).clamp(1, last),
            facing=facing.argmax(-1),
            holding=holding.argmax(-1).bool(),
            box_pos=(state.box_pos + self.moves[box_move.argmax(-1)]).clamp(1, last),
            box_locked=locked.argmax(-1).bool(),
            t=state.t + 1,
        )

    @torch.no_grad()
    def visible(self, state: BoardState) -> torch.Tensor:
        """The cells each agent sees, ``(B, A, S, S)`` bool."""
        blocking = blocking_windows(state, self.cfg.view_radius)
        seen = self.view(blocking.flatten(0, 1), state.facing.flatten()) > 0
        return seen.view_as(blocking) & ~blind(state, self.cfg)[..., None, None]

    def loss(
        self,
        state: BoardState,
        actions: torch.Tensor,
        following: BoardState,
        visible: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Training loss on recorded steps.

        Args:
            state: the states before the step.
            actions: ``(B, A)`` the actions of all agents.
            following: the states after it, in the same episode.
            visible: ``(B, A, S, S)`` bool, what the agents saw in ``state``.

        Returns:
            The loss, and for each part the share of wrong predictions.
        """
        agent_logits, box_logits = self.dynamics(state, actions)
        targets = {
            "agent_move": self._move_index(following.pos - state.pos),
            "agent_facing": following.facing,
            "agent_holding": following.holding.long(),
            "box_move": self._move_index(following.box_pos - state.box_pos),
            "box_locked": following.box_locked.long(),
        }
        total, errors = torch.zeros((), device=actions.device), {}
        for (name, target), logits in zip(
            targets.items(), (*agent_logits, *box_logits), strict=True
        ):
            total = total + F.cross_entropy(logits.flatten(0, 1), target.flatten())
            errors[name] = (logits.argmax(-1) != target).float().mean()

        sighted = ~blind(state, self.cfg)  # nothing to learn from agents that see nothing
        blocking = blocking_windows(state, self.cfg.view_radius)[sighted]
        logits = self.view(blocking, state.facing[sighted])
        seen = visible[sighted]
        total = total + F.binary_cross_entropy_with_logits(logits, seen.float())
        wrong = (logits > 0) != seen
        errors["view_cell"] = wrong.float().mean()
        errors["view_window"] = wrong.flatten(1).any(dim=1).float().mean()
        return total, errors

    def _move_index(self, delta: torch.Tensor) -> torch.Tensor:
        return (delta[..., None, :] == self.moves).all(dim=-1).long().argmax(dim=-1)
