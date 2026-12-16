"""Pool of past policies to play against."""

import copy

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
        snapshot = {name: w.detach().clone() for name, w in policy.state_dict().items()}
        self.snapshots.append(snapshot)
        if len(self.snapshots) > self.max_size:
            self.snapshots.pop(0)

    def sample(self, latest: nn.Module, rng: np.random.Generator) -> nn.Module:
        """Choose an opponent: ``latest`` itself, or a new module holding a past snapshot.

        Must not modify ``latest``, and returns it while the pool is empty.
        """
        if not self.snapshots or rng.random() < self.latest_prob:
            return latest

        opponent = copy.deepcopy(latest)
        i = rng.integers(len(self.snapshots))
        opponent.load_state_dict(self.snapshots[i])
        return opponent
