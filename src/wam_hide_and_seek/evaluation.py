"""Playing policies against each other under fixed conditions to measure their strength.

Self-play returns do not show progress, because the opponent improves as well. Here every
match with the same settings and seed starts from the same maps and positions, so results
of different policies can be compared directly.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .envs import (
    N_ACTIONS,
    BoxStatsEnv,
    EnvConfig,
    HideAndSeekParallelEnv,
    MapPool,
    VecHideAndSeek,
)
from .ppo import ActorCritic, collect_rollout, load_checkpoint

# Training maps are generated from the run's seed (0, 1, 2, ...); this one is kept away
# from those, so evaluation maps are new to every policy.
EVAL_MAP_SEED = 1_000_000

ROLES = ("seeker", "hider")


class RandomPolicy(nn.Module):
    """Chooses every action with equal probability; same interface as ``ActorCritic``."""

    def __init__(self, n_actions: int = N_ACTIONS) -> None:
        super().__init__()
        self.n_actions = n_actions

    def initial_state(self, n: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(1, n, 1, device=device)

    def forward(
        self, grid: torch.Tensor, vector: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = torch.zeros(*grid.shape[:2], self.n_actions, device=grid.device)
        return logits, torch.zeros(grid.shape[:2], device=grid.device), state


@dataclass(frozen=True)
class MatchResult:
    """Outcome of many episodes between one seeker and one hider policy."""

    seeker_returns: np.ndarray  # (episodes,), the hiders' returns are the negatives
    chase_steps: int  # steps per episode after the preparation phase
    # Mean of each of envs.BOX_STATS over the episodes; empty in games without boxes.
    box_stats: dict[str, float] = field(default_factory=dict)

    @property
    def seeker_win_rate(self) -> float:
        """Share of episodes won by the seekers; a draw counts as half a win.

        The seekers win an episode when they see a hider in more than half of the chase.
        """
        wins = (self.seeker_returns > 0) + 0.5 * (self.seeker_returns == 0)
        return float(wins.mean())

    @property
    def seen_rate(self) -> float:
        """Share of the chase in which a hider was seen."""
        return float((self.seeker_returns.mean() / self.chase_steps + 1) / 2)

    @property
    def mean_return(self) -> float:
        return float(self.seeker_returns.mean())

    @property
    def return_stderr(self) -> float:
        """Standard error of :attr:`mean_return` over episodes (not over training seeds)."""
        n = len(self.seeker_returns)
        return float(self.seeker_returns.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")


def play_match(
    seeker: nn.Module,
    hider: nn.Module,
    cfg: EnvConfig,
    map_pool: MapPool,
    episodes: int = 1024,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> MatchResult:
    """Play ``episodes`` episodes, sampling actions from both policies.

    The global random state of torch is left as it was.
    """
    env_class = BoxStatsEnv if cfg.n_boxes else VecHideAndSeek
    env = env_class(cfg, episodes, map_pool=map_pool, seed=seed)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        rollout = collect_rollout(env, seeker, hider, learner_is_seeker=True, device=device)
    # All seekers of a team get the same reward, so the first one stands for the team.
    returns = rollout.rewards.sum(dim=0).reshape(episodes, cfg.n_seekers)[:, 0]
    box_stats = (
        {name: float(values.mean()) for name, values in env.episode_stats.items()}
        if cfg.n_boxes
        else {}
    )
    return MatchResult(returns.cpu().numpy(), cfg.max_steps - cfg.prep_steps, box_stats)


def load_run(
    run_dir: str | Path, snapshots: int = 0, device: torch.device | str = "cpu"
) -> tuple[EnvConfig, dict[str, dict[str, nn.Module]]]:
    """Read a PPO run written by ``scripts/train_ppo.py``.

    Args:
        run_dir: directory of the run.
        snapshots: number of past policies to load, evenly spaced over those still kept.
        device: device of the policies.

    Returns:
        ``(env_cfg, {role: {name: policy}})``, oldest policy first. The final policy is
        named after the run, a past one ``<run>@<millions of environment steps>M``.
    """
    run_dir = Path(run_dir)
    ckpt = load_checkpoint(run_dir / "checkpoint.pt", device)
    cfg, env_cfg = ckpt["cfg"], EnvConfig(**ckpt["env_cfg"])
    env = VecHideAndSeek(env_cfg, 1, map_pool=MapPool.generate(env_cfg, 1, seed=0))
    steps_per_iteration = len(ROLES) * cfg["num_envs"] * env_cfg.max_steps

    def build(state_dict: dict) -> nn.Module:
        policy = ActorCritic(env.grid_shape, env.vector_size, env.n_actions, cfg["hidden_size"])
        policy.load_state_dict(state_dict)
        return policy.to(device)

    policies = {}
    for role in ROLES:
        pool = ckpt["pools"][role]
        # The pool holds the most recent snapshots, taken every snapshot_interval iterations.
        newest = ckpt["iteration"] // cfg["snapshot_interval"]
        picked = np.unique(np.linspace(0, len(pool) - 1, min(snapshots, len(pool))).astype(int))
        policies[role] = {}
        for i in picked:
            iteration = (newest - (len(pool) - 1 - i)) * cfg["snapshot_interval"]
            millions = iteration * steps_per_iteration / 1e6
            policies[role][f"{run_dir.name}@{millions:.2f}M"] = build(pool[i])
        policies[role][run_dir.name] = build(ckpt["policies"][role])
    return env_cfg, policies


@torch.no_grad()
def record_episode(
    seeker: nn.Module,
    hider: nn.Module,
    cfg: EnvConfig,
    map_pool: MapPool,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> tuple[list[np.ndarray], float]:
    """Play one episode and draw every step.

    ``seed`` fixes the map, the start positions and the action sampling, so episodes of
    different policies with the same seed can be shown side by side.

    Returns:
        ``(frames, seeker_return)`` with ``cfg.max_steps + 1`` RGB frames.
    """
    env = HideAndSeekParallelEnv(cfg, map_pool=map_pool, render_mode="rgb_array")
    generator = torch.Generator().manual_seed(seed)
    names = env.possible_agents
    teams = [(seeker, names[: cfg.n_seekers]), (hider, names[cfg.n_seekers :])]
    states = [policy.initial_state(len(team), device) for policy, team in teams]

    obs, _ = env.reset(seed=seed)
    frames, seeker_return = [env.render()], 0.0
    while env.agents:
        actions = {}
        for k, (policy, team) in enumerate(teams):
            grid, vector = (
                torch.from_numpy(np.stack([obs[a][key] for a in team]))[None].to(device)
                for key in ("grid", "vector")
            )
            logits, _, states[k] = policy(grid, vector, states[k])
            probs = logits[0].softmax(-1).cpu()
            chosen = torch.multinomial(probs, 1, generator=generator)[:, 0]
            actions.update(zip(team, chosen.tolist(), strict=True))
        obs, rewards, _, _, _ = env.step(actions)
        seeker_return += rewards[names[0]]
        frames.append(env.render())
    return frames, seeker_return
