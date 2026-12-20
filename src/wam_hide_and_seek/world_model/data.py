"""Recorded games to train the world model on."""

from dataclasses import fields

import numpy as np
import torch
from torch import nn

from ..envs import VecHideAndSeek
from ..ppo import team_obs
from .state import BoardState

# Share of random actions, drawn for every environment. Without random play the model would
# hardly see the situations that a policy at the start of its training gets into.
RANDOM_SHARES = (0.0, 0.1, 0.3, 1.0)


class Recording:
    """Steps of real games, ready to be sampled as tensors.

    ``state`` holds the ``T + 1`` states of every episode one after the other, and
    ``actions`` and ``visible`` belong to the first ``T`` of them.
    """

    def __init__(
        self, state: BoardState, actions: torch.Tensor, visible: torch.Tensor, window_size: int
    ) -> None:
        """
        Args:
            state: ``(T + 1) * B`` states, time first.
            actions: ``(T * B, A)`` uint8.
            visible: ``(T * B, A, n)`` uint8, what the agents saw, packed by ``np.packbits``.
            window_size: side length ``S`` of the visible windows.
        """
        self.state, self.actions, self.visible = state, actions, visible
        self.window_size = window_size
        self.num_envs = len(state.t) - len(actions)

    def __len__(self) -> int:
        return len(self.actions)

    def take(self, idx: torch.Tensor) -> tuple[BoardState, torch.Tensor, BoardState, torch.Tensor]:
        """``(state, actions, following, visible)`` of the steps ``idx``."""
        bits = torch.arange(7, -1, -1, device=idx.device)
        visible = (self.visible[idx][..., None] >> bits & 1).bool().flatten(-2)
        s = self.window_size
        visible = visible[..., : s * s].unflatten(-1, (s, s))
        following = _wide(self.state[idx + self.num_envs])
        return _wide(self.state[idx]), self.actions[idx].long(), following, visible


_INTS = ("pos", "facing", "box_pos", "t")


def _wide(state: BoardState) -> BoardState:
    """Undo the compact storage of the integer fields."""
    values = {f.name: getattr(state, f.name) for f in fields(state)}
    return BoardState(**{k: v.long() if k in _INTS else v for k, v in values.items()})


@torch.no_grad()
def record_games(
    env: VecHideAndSeek,
    seeker: nn.Module,
    hider: nn.Module,
    rng: np.random.Generator,
    device: torch.device | str = "cpu",
) -> Recording:
    """Play one episode in every environment, with some of the actions replaced by random ones."""
    obs, info = env.reset()
    walls = env.state.walls.copy()
    b, a, steps = env.num_envs, env.n_agents, env.cfg.max_steps
    share = rng.choice(RANDOM_SHARES, size=(b, 1))
    teams = [(seeker, env.is_seeker), (hider, ~env.is_seeker)]
    memory = [policy.initial_state(b * int(team.sum()), device) for policy, team in teams]

    states, all_actions, all_visible = [info], [], []
    for _ in range(steps):
        actions = np.zeros((b, a), dtype=np.int64)
        for k, (policy, team) in enumerate(teams):
            grid, vector = team_obs(obs, team, device)
            logits, _, memory[k] = policy(grid[None], vector[None], memory[k])
            chosen = torch.distributions.Categorical(logits=logits[0]).sample()
            actions[:, team] = chosen.view(b, -1).cpu().numpy()
        random = rng.integers(0, env.n_actions, size=(b, a))
        actions = np.where(rng.random((b, a)) < share, random, actions)
        all_actions.append(actions.astype(np.uint8))
        all_visible.append(np.packbits(obs["grid"][:, :, 0].reshape(b, a, -1), axis=-1))
        obs, _, _, _, info = env.step(actions)
        states.append(info.get("final_info", info))

    def stack(values: list[np.ndarray], dtype: type) -> torch.Tensor:
        return torch.from_numpy(np.concatenate(values).astype(dtype)).to(device)

    state = BoardState(
        walls=torch.from_numpy(walls).to(device).repeat(steps + 1, 1, 1),
        pos=stack([s["pos"] for s in states], np.int8),
        facing=stack([s["facing"] for s in states], np.int8),
        holding=stack([s["held"] >= 0 for s in states], np.bool_),
        box_pos=stack([s["box_pos"] for s in states], np.int8),
        box_locked=stack([s["box_locked"] for s in states], np.bool_),
        t=stack([s["t"] for s in states], np.int16),
    )
    return Recording(
        state, stack(all_actions, np.uint8), stack(all_visible, np.uint8), env.cfg.window_size
    )
