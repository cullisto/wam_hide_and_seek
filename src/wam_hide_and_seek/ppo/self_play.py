"""Pool of past policies to play against."""

import numpy as np
import torch
from torch import nn


class OpponentPool:
    """Snapshots of one role's past policies.

    ``snapshots`` holds plain ``state_dict`` copies, so checkpoints can store it as is.
    """

    def __init__(self, max_size: int, latest_prob: float) -> None:
        """
        Args:
            max_size: maximum number of snapshots to keep.
            latest_prob: probability that :meth:`sample` returns the latest policy.
        """
        self.max_size = max_size
        self.latest_prob = latest_prob
        self.snapshots: list[dict[str, torch.Tensor]] = []

    def add(self, policy: nn.Module) -> None:
        """Store a copy of ``policy``'s parameters, dropping a snapshot if the pool is full."""
        raise NotImplementedError("OpponentPool.add")

    def sample(self, latest: nn.Module, rng: np.random.Generator) -> nn.Module:
        """Choose an opponent: ``latest`` itself, or a new module holding a past snapshot.

        Must not modify ``latest``, and returns it while the pool is empty.
        """
        raise NotImplementedError("OpponentPool.sample")
