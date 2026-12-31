"""How far the world model can be trusted."""

import torch
from torch import nn

from ..envs import VecHideAndSeek
from ..ppo import collect_rollout
from .data import Recording
from .imagination import imagine_rollout
from .model import WorldModel
from .state import observe


@torch.no_grad()
def one_step_errors(model: WorldModel, recording: Recording, batch: int = 4096) -> dict[str, float]:
    """Share of wrong predictions one step ahead, on all steps of ``recording``."""
    sums: dict[str, float] = {}
    device = recording.actions.device
    for idx in torch.arange(len(recording), device=device).split(batch):
        _, errors = model.loss(*recording.take(idx))
        for name, value in errors.items():
            sums[name] = sums.get(name, 0.0) + value.item() * len(idx)
    return {name: value / len(recording) for name, value in sums.items()}


@torch.no_grad()
def open_loop_accuracy(
    model: WorldModel, recording: Recording, horizons: tuple[int, ...] = (1, 5, 20, 40, 80)
) -> list[dict[str, float]]:
    """Replay the recorded actions inside the model from the first state of every episode.

    For each horizon: the share of agents and boxes that are right, the same for the boxes
    that were really moved away from where they started (few, so errors there hide in the
    other numbers), the share of games in which everything is right, and how often the model
    agrees on whether a hider is seen.
    """
    n = recording.num_envs
    steps = len(recording) // n
    first = torch.arange(n, device=recording.actions.device)
    state, *_ = recording.take(first)
    begin = state.box_pos
    rows = []
    for k in range(steps):
        _, actions, truth, _ = recording.take(first + k * n)
        state = model.step(state, actions)
        if k + 1 not in horizons:
            continue
        agents = (state.pos == truth.pos).all(-1) & (state.facing == truth.facing)
        agents &= state.holding == truth.holding
        boxes = (state.box_pos == truth.box_pos).all(-1) & (state.box_locked == truth.box_locked)
        moved = (truth.box_pos != begin).any(-1)
        row = {
            "step": k + 1,
            "agents": agents.float().mean().item(),
            "boxes": boxes.float().mean().item(),
            "moved_boxes": boxes[moved].float().mean().item() if moved.any() else 1.0,
            "games": (agents.all(1) & boxes.all(1)).float().mean().item(),
        }
        if k + 1 < steps:  # what agents see after the last step is not recorded
            _, _, _, visible = recording.take(first + (k + 1) * n)
            found = observe(state, model.visible(state), model.cfg)[2]
            true_found = observe(truth, visible, model.cfg)[2]
            row["found"] = (found == true_found).float().mean().item()
        rows.append(row)
    return rows


@torch.no_grad()
def compare_returns(
    model: WorldModel,
    env: VecHideAndSeek,
    seeker: nn.Module,
    hider: nn.Module,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Mean hider return of the same policies in the real game and in imagined ones."""
    result = {}
    for name, rollout in (
        ("real", collect_rollout(env, hider, seeker, False, device)),
        ("imagined", imagine_rollout(model, env, hider, seeker, False, device)),
    ):
        returns = rollout.rewards.sum(dim=0)[:: env.cfg.n_hiders]
        result[name] = returns.mean().item()
        result[f"{name}_stderr"] = (returns.std() / len(returns) ** 0.5).item()
    return result
