"""PPO self-play baseline.

The functions that raise ``NotImplementedError`` are the algorithm itself, left to be
written by hand; ``tests/ppo/test_algorithm.py`` checks them once they are filled in.
"""

from .checkpoint import load_checkpoint, save_checkpoint
from .config import PPOConfig
from .network import ActorCritic
from .ppo import compute_gae, ppo_update
from .rollout import Rollout, collect_rollout, team_obs
from .self_play import OpponentPool

__all__ = [
    "ActorCritic",
    "OpponentPool",
    "PPOConfig",
    "Rollout",
    "collect_rollout",
    "compute_gae",
    "load_checkpoint",
    "ppo_update",
    "save_checkpoint",
    "team_obs",
]
