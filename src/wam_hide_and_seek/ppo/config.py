"""Hyperparameters of PPO self-play."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PPOConfig:
    """Common PPO starting values, only lightly adjusted to this environment.

    ``num_envs`` and ``learning_rate`` come from a comparison of 2M-step runs (one seed
    each). With 256 environments and 3e-4 the policies barely improved on random play:
    more environments mean fewer updates for the same number of steps.

    A rollout always covers one whole episode (``EnvConfig.max_steps`` steps), so there
    is no rollout length here. See :mod:`~.rollout` for why.
    """

    num_envs: int = 64
    total_env_steps: int = 50_000_000

    learning_rate: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    # Rewards are multiplied by this before computing advantages and returns. Unscaled
    # episode returns reach +-60; the value loss then dominates the clipped gradient and neither
    # the value nor the policy learns well.
    reward_scale: float = 0.1
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    num_minibatches: int = 4

    hidden_size: int = 128

    # Estimate the advantages with a separate value network that sees the whole board
    # (CentralCritic) instead of the value head of the policy, which only knows what one
    # agent has seen. The policy still acts on its own observations. The critic's epochs
    # reuse learning_rate and max_grad_norm; its minibatches are single steps, not episodes.
    central_critic: bool = False
    critic_epochs: int = 2
    critic_minibatches: int = 32

    # Self-play: probability of facing the latest opponent instead of a past snapshot,
    # number of snapshots kept, and iterations between snapshots. The pool spans the last
    # pool_size * snapshot_interval iterations, about 80% of a run with the defaults above;
    # shorten the interval for short runs.
    latest_prob: float = 0.8
    pool_size: int = 20
    snapshot_interval: int = 200

    def __post_init__(self) -> None:
        for name in (
            "num_envs",
            "total_env_steps",
            "update_epochs",
            "num_minibatches",
            "hidden_size",
            "critic_epochs",
            "critic_minibatches",
            "pool_size",
            "snapshot_interval",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.reward_scale <= 0:
            raise ValueError(f"reward_scale must be > 0, got {self.reward_scale}")
        for name in ("gamma", "gae_lambda", "latest_prob"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {getattr(self, name)}")
        if self.num_minibatches > self.num_envs:
            raise ValueError("num_minibatches must be <= num_envs (minibatches split envs)")
