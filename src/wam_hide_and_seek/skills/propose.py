"""Stateful preparation proposals for batched search."""

import numpy as np
import torch

from .board import render_env


class SkillProposer:
    """Keep one latent per row and hider until the next chunk boundary."""

    def __init__(self, model, horizon, temperature=1.0, sample_actions=True, p_primitive=0.0):
        if horizon < 1 or temperature < 0 or not 0 <= p_primitive <= 1:
            raise ValueError("Invalid horizon, temperature or primitive probability")
        self.model = model
        self.horizon = horizon
        self.temperature = temperature
        self.sample_actions = sample_actions
        self.p_primitive = p_primitive
        self.reset(0)

    def reset(self, B):
        self.z = None
        self.last_sample = np.full(B, -1, dtype=np.int64)

    @property
    def code_indices(self):
        """Current FSQ indices (B, n_hiders), or None."""
        if self.model.latent == "fsq" and self.z is not None:
            return self.model.code_index(self.z)
        return None

    def reorder(self, index):
        self.last_sample = self.last_sample[index]
        if self.z is not None:
            self.z = self.z[torch.as_tensor(index, device=self.z.device)]

    @torch.no_grad()
    def act(self, env, rng=None):
        """Hider actions (B, n_hiders). Torch samples skills and decoded actions."""
        b, h = env.num_envs, env.cfg.n_hiders
        device = next(self.model.parameters()).device
        views = [
            render_env(env, torch.full((b,), i, device=device))
            for i in range(env.cfg.n_seekers, env.n_agents)
        ]
        grid, vector = (torch.stack(items, 1) for items in zip(*views, strict=True))
        if self.z is None:
            self.reset(b)
            self.z = grid.new_empty(b, h, self.model.z_dim)
        t = env.state.t
        refresh = (self.last_sample < 0) | ((t % self.horizon == 0) & (t != self.last_sample))
        if refresh.any():
            rows = torch.as_tensor(np.flatnonzero(refresh), device=device)
            z = self.model.prior_sample(
                grid[rows].flatten(0, 1), vector[rows].flatten(0, 1), self.temperature
            )
            self.z[rows] = z.view(-1, h, self.model.z_dim)
            self.last_sample[refresh] = t[refresh]
        logits = self.model.decode(grid.flatten(0, 1), vector.flatten(0, 1), self.z.flatten(0, 1))
        actions = (
            torch.multinomial(logits.softmax(-1), 1) if self.sample_actions else logits.argmax(-1)
        )
        actions = actions.view(b, h).cpu().numpy()
        if self.p_primitive:
            if rng is None:
                rng = np.random.default_rng()
            replace = rng.random((b, h)) < self.p_primitive
            actions[replace] = rng.integers(env.n_actions, size=replace.sum())
        return actions
