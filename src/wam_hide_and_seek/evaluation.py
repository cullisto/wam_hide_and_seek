"""Playing policies against each other under fixed conditions to measure their strength.

Self-play returns do not show progress, because the opponent improves as well. Here every
match with the same settings and seed starts from the same maps and positions, so results
of different policies can be compared directly.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .envs import N_ACTIONS, EnvConfig, MapPool, VecHideAndSeek
from .ppo import collect_rollout

# Training maps are generated from the run's seed (0, 1, 2, ...); this one is kept away
# from those, so evaluation maps are new to every policy.
EVAL_MAP_SEED = 1_000_000


class RandomPolicy(nn.Module):
    """Chooses every action with equal probability; same interface as ``ActorCritic``."""

    def initial_state(self, n: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(1, n, 1, device=device)

    def forward(
        self, grid: torch.Tensor, vector: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = torch.zeros(*grid.shape[:2], N_ACTIONS, device=grid.device)
        return logits, torch.zeros(grid.shape[:2], device=grid.device), state


@dataclass(frozen=True)
class MatchResult:
    """Outcome of many episodes between one seeker and one hider policy."""

    seeker_returns: np.ndarray  # (episodes,), the hiders' returns are the negatives
    chase_steps: int  # steps per episode after the preparation phase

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
    env = VecHideAndSeek(cfg, episodes, map_pool=map_pool, seed=seed)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        rollout = collect_rollout(env, seeker, hider, learner_is_seeker=True, device=device)
    # All seekers of a team get the same reward, so the first one stands for the team.
    returns = rollout.rewards.sum(dim=0).reshape(episodes, cfg.n_seekers)[:, 0]
    return MatchResult(returns.cpu().numpy(), cfg.max_steps - cfg.prep_steps)
