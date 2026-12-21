"""Collect preparation phases and draw single-hider chunks on demand."""

import numpy as np
import torch

from ..envs import VecHideAndSeek
from ..envs.vec_env import EnvState
from ..ppo.rollout import team_obs
from .board import STATE_FIELDS, PrepEpisodes, render

SOURCE_TAGS = {"random": 0, "policy": 1}


def _record(env, tag, choose, obs=None):
    """Record states before each action and after the last step."""
    b, t, a = env.num_envs, env.cfg.prep_steps, env.n_agents
    state = env.state
    history = {}
    for key in STATE_FIELDS:
        value = getattr(state, key)
        dtype = bool if value.dtype == bool else np.int8
        history[key] = np.empty((b, t + 1, *value.shape[1:]), dtype)
    actions = np.zeros((b, t, a), np.int8)
    for i in range(t + 1):
        for key, array in history.items():
            array[:, i] = getattr(state, key)
        if i < t:
            actions[:, i, env.cfg.n_seekers :] = choose(i, obs)
            obs = env.step(actions[:, i])[0]
    return PrepEpisodes(
        **history,
        walls=state.walls,
        box_shape=state.box_shape.astype(np.int8),
        actions=actions,
        source=np.full(b, tag, np.int8),
        n_seekers=env.cfg.n_seekers,
    )


def episodes_from_actions(cfg, map_pool, starts, actions, source_tag) -> PrepEpisodes:
    """Replay hider actions (E, T, n_hiders) without mutating starts."""
    if actions.shape != (len(starts["t"]), cfg.prep_steps, cfg.n_hiders):
        raise ValueError("Expected (episodes, prep_steps, n_hiders) actions")
    env = VecHideAndSeek(cfg, len(actions), map_pool)
    env.state = EnvState(**{k: v.copy() for k, v in starts.items()})
    return _record(env, source_tag, lambda i, obs: actions[:, i])


@torch.no_grad()
def collect_prep_episodes(
    cfg, map_pool, n, source, policy=None, temperature=1.0, seed=0, device="cpu", batch=1024
) -> PrepEpisodes:
    """Collect E = n fresh resets with uniform or recurrent hider actions."""
    if source not in SOURCE_TAGS or (source == "policy" and (policy is None or temperature <= 0)):
        raise ValueError("Expected random or policy with a policy and positive temperature")
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=device).manual_seed(seed)

    def collect(size):
        env = VecHideAndSeek(cfg, size, map_pool, seed=int(rng.integers(2**32)))
        obs, _ = env.reset()
        if source == "policy":
            state = policy.initial_state(size * cfg.n_hiders, device)

        def choose(i, obs):
            nonlocal state
            if source == "random":
                return rng.integers(cfg.n_actions, size=(size, cfg.n_hiders))
            grid, vector = team_obs(obs, ~env.is_seeker, device)
            logits, _, state = policy(grid[None], vector[None], state)
            probs = (logits[0] / temperature).softmax(-1)
            return torch.multinomial(probs, 1, generator=generator).view(size, -1).cpu().numpy()

        return _record(env, SOURCE_TAGS[source], choose, obs)

    return PrepEpisodes.concatenate([collect(min(batch, n - i)) for i in range(0, n, batch)])


def chunk_change(episodes, horizon):
    """Endpoint changes per window (E, T - H + 1), shared by all hiders."""
    if not 1 <= horizon <= episodes.actions.shape[1]:
        raise ValueError("horizon must be between 1 and prep_steps")

    def changed(x):
        return x[:, horizon:] != x[:, :-horizon]

    moved = changed(episodes.pos[:, :, episodes.n_seekers :]).any(-1).sum(-1)
    moved += changed(episodes.box_pos).any(-1).sum(-1)
    moved += changed(episodes.box_locked).sum(-1)
    return moved.astype(np.float32)


def duplicate_idle(episodes, horizon):
    """Idle windows (E, T - H + 1) that repeat the previous window exactly.

    A window is idle when every hider plays STAY throughout it and the state does not
    change. Consecutive idle windows of one episode differ only in ``t``, so all but the
    first of each run are marked as duplicates.
    """
    hiders = episodes.actions[:, :, episodes.n_seekers :]
    steps = hiders.shape[1]
    width = steps - horizon + 1
    stay = (hiders == 0).all(-1)  # (E, T)
    fields = [episodes.pos, episodes.facing, episodes.box_pos, episodes.box_locked, episodes.held]
    same = np.ones(stay.shape, bool)  # state before step t equals state after it
    for x in fields:
        flat = x.reshape(*x.shape[:2], -1)
        same &= (flat[:, 1:] == flat[:, :-1]).all(-1)
    idle_step = stay & same
    idle = np.stack([idle_step[:, t : t + horizon].all(1) for t in range(width)], 1)
    duplicate = np.zeros_like(idle)
    duplicate[:, 1:] = idle[:, 1:] & idle[:, :-1]
    return duplicate


class ChunkSampler:
    """Sample a source, a weighted window in that source and a uniform hider."""

    def __init__(
        self,
        episodes,
        horizon,
        weights=None,
        priority_alpha=0.0,
        priority_eps=0.5,
        seed=0,
        *,
        changed_only=False,
        dedupe_idle=False,
    ):
        self.episodes = episodes
        self.cfg = episodes.config()
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)
        change = chunk_change(episodes, horizon)
        self.width = change.shape[1]
        duplicate = duplicate_idle(episodes, horizon) if dedupe_idle else None
        self.groups = []
        masses = []
        for tag in np.unique(episodes.source):
            rows = np.flatnonzero(episodes.source == tag)
            delta = change[rows].ravel().astype(float)
            priority = (delta + priority_eps) ** priority_alpha
            if changed_only:
                priority[delta == 0] = 0
            if duplicate is not None:
                priority[duplicate[rows].ravel()] = 0
            mass = len(delta) if weights is None else weights.get(int(tag), 0)
            if mass < 0 or (priority < 0).any() or not np.isfinite(priority).all():
                raise ValueError("Invalid sampling weights")
            if mass and priority.sum() > 0:
                # Compute once, so each draw costs only a binary search.
                cdf = priority.cumsum()
                self.groups.append((rows, cdf / cdf[-1]))
                masses.append(mass)
        if not masses:
            raise ValueError("No chunks with positive weight")
        self.probs = np.asarray(masses) / sum(masses)

    def sample(self, batch, device="cpu"):
        """Return grids (B, H, C, N, N), vectors (B, H, 6) and actions (B, H)."""
        source = self.rng.choice(len(self.groups), batch, p=self.probs)
        ep = np.empty(batch, dtype=np.int64)
        start = np.empty_like(ep)
        for group, (rows, cdf) in enumerate(self.groups):
            mask = source == group
            index = cdf.searchsorted(self.rng.random(mask.sum()), side="right")
            ep[mask] = rows[index // self.width]
            start[mask] = index % self.width
        cfg = self.cfg
        e = ep.repeat(self.horizon)
        t = (start[:, None] + np.arange(self.horizon)).ravel()
        agent = self.rng.integers(cfg.n_seekers, cfg.n_agents, batch).repeat(self.horizon)
        data = self.episodes

        def tensor(x):
            return torch.as_tensor(x, device=device)

        grid, vector = render(
            cfg,
            tensor(data.walls[e]),
            tensor(data.pos[e, t]),
            tensor(data.facing[e, t]),
            tensor(data.box_pos[e, t]),
            tensor(data.box_shape[e]),
            tensor(data.box_locked[e, t]),
            tensor(data.held[e, t]),
            tensor(t),
            tensor(agent),
        )
        actions = tensor(data.actions[e, t, agent]).long()
        return (
            grid.view(batch, self.horizon, *grid.shape[1:]),
            vector.view(batch, self.horizon, -1),
            actions.view(batch, self.horizon),
        )
