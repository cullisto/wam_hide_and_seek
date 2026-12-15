"""Hyperparameters of PPO self-play."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PPOConfig:
    """Common PPO starting values; none of them has been tuned for this environment.

    A rollout always covers one whole episode (``EnvConfig.max_steps`` steps), so there
    is no rollout length here. See :mod:`~.rollout` for why.
    """

    num_envs: int = 1024
    total_env_steps: int = 50_000_000

    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    num_minibatches: int = 4

    hidden_size: int = 128

    # Self-play: probability of facing the latest opponent instead of a past snapshot,
    # number of snapshots kept, and iterations between snapshots.
    latest_prob: float = 0.8
    pool_size: int = 20
    snapshot_interval: int = 10

    def __post_init__(self) -> None:
        for name in (
            "num_envs",
            "total_env_steps",
            "update_epochs",
            "num_minibatches",
            "hidden_size",
            "pool_size",
            "snapshot_interval",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        for name in ("gamma", "gae_lambda", "latest_prob"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {getattr(self, name)}")
        if self.num_minibatches > self.num_envs:
            raise ValueError("num_minibatches must be <= num_envs (minibatches split envs)")
