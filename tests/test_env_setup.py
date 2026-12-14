"""Smoke test: the core dependencies import and the package is installed."""


def test_imports() -> None:
    import gymnasium
    import numpy as np
    import pettingzoo
    import torch

    import wam_hide_and_seek

    assert wam_hide_and_seek.__version__
    assert gymnasium.__version__ and pettingzoo.__version__
    assert torch.from_numpy(np.zeros(3)).sum().item() == 0.0
