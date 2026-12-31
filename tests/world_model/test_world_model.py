"""The imagined game must be the real one whenever the predictions are right."""

import numpy as np
import pytest
import torch

from wam_hide_and_seek.envs import EnvConfig, MapPool, VecHideAndSeek
from wam_hide_and_seek.envs.visibility import build_ray_table, visible_from_windows
from wam_hide_and_seek.evaluation import RandomPolicy
from wam_hide_and_seek.ppo import ActorCritic, PPOConfig, compute_gae, ppo_update
from wam_hide_and_seek.world_model import (
    BoardState,
    WorldModel,
    imagine_rollout,
    join_rollouts,
    observe,
    record_games,
)
from wam_hide_and_seek.world_model.state import blind, blocking_windows

CFG = EnvConfig(
    n_seekers=2, n_hiders=2, n_boxes=6, n_rooms=(1, 4), prep_steps=8, max_steps=24,
    view_radius=10, view_angle=135.0,
)  # fmt: skip


def make_env(num_envs: int = 32, seed: int = 0) -> VecHideAndSeek:
    return VecHideAndSeek(CFG, num_envs, map_pool=MapPool.generate(CFG, 20, seed=0), seed=seed)


class TrueGame:
    """Plays with the rules of the environment behind the interface of the world model."""

    cfg = CFG

    def __init__(self, env: VecHideAndSeek) -> None:
        self.env = env
        self.states = []

    def step(self, state: BoardState, actions: torch.Tensor) -> BoardState:
        info = self.env.step(actions.numpy())[-1]
        last = info.get("final_info", info)
        self.states.append(last)
        return BoardState(
            state.walls,
            torch.from_numpy(last["pos"]),
            torch.from_numpy(last["facing"]),
            torch.from_numpy(last["held"] >= 0),
            torch.from_numpy(last["box_pos"]),
            torch.from_numpy(last["box_locked"]),
            torch.from_numpy(last["t"]),
        )

    def visible(self, state: BoardState) -> torch.Tensor:
        table = build_ray_table(CFG.view_radius, CFG.view_angle)
        blocking = blocking_windows(state, CFG.view_radius).numpy()
        seen = torch.from_numpy(visible_from_windows(blocking, state.facing.numpy(), table))
        return seen & ~blind(state, CFG)[..., None, None]


def test_observations_match_the_environment() -> None:
    env = make_env()
    obs, _ = env.reset()
    rng = np.random.default_rng(1)
    game = TrueGame(env)
    for _ in range(CFG.max_steps - 1):
        obs, rewards, *_ = env.step(rng.integers(0, env.n_actions, (env.num_envs, env.n_agents)))
        state = BoardState.from_env(env)
        visible = game.visible(state)
        assert np.array_equal(visible.numpy(), obs["grid"][:, :, 0])
        grid, vector, found = observe(state, visible, CFG)
        assert np.array_equal(grid.numpy(), obs["grid"])
        np.testing.assert_allclose(vector.numpy(), obs["vector"], atol=1e-6)
        if state.t[0] > CFG.prep_steps:
            assert np.array_equal(found.numpy(), rewards[:, 0] > 0)


@pytest.mark.parametrize("learner_is_seeker", [True, False])
def test_imagined_rollout_equals_the_real_one_with_true_rules(learner_is_seeker: bool) -> None:
    from wam_hide_and_seek.ppo import collect_rollout

    torch.manual_seed(0)
    env = make_env(seed=3)
    make = lambda: ActorCritic(env.grid_shape, env.vector_size, env.n_actions, 16)  # noqa: E731
    learner, opponent = make(), make()
    torch.manual_seed(5)
    real = collect_rollout(env, learner, opponent, learner_is_seeker)
    env = make_env(seed=3)
    torch.manual_seed(5)
    imagined = imagine_rollout(TrueGame(env), env, learner, opponent, learner_is_seeker)
    for name in real.__dataclass_fields__:
        expected, actual = getattr(real, name), getattr(imagined, name)
        if expected is None:  # critic_obs, recorded only if asked for
            assert actual is None, name
        else:
            assert torch.equal(expected, actual), name


def test_recorded_steps_belong_together() -> None:
    env = make_env(8)
    policy = RandomPolicy(env.n_actions)
    recording = record_games(env, policy, policy, np.random.default_rng(0))
    assert len(recording) == CFG.max_steps * 8
    state, actions, following, visible = recording.take(torch.arange(len(recording)))
    assert torch.equal(following.t, state.t + 1)
    assert torch.equal(following.walls, state.walls)
    assert (following.pos - state.pos).abs().sum(-1).max() == 1
    assert torch.equal(visible, TrueGame(env).visible(state))
    assert actions.shape == (len(recording), 4)
    # Prediction targets can express every change.
    model = WorldModel(CFG, channels=8, blocks=1, view_hidden=16)
    moved = model.moves[model._move_index(following.box_pos - state.box_pos)]
    assert torch.equal(moved, following.box_pos - state.box_pos)


def test_view_turns_the_window_the_right_way() -> None:
    model = WorldModel(CFG, channels=8, blocks=1, view_hidden=16)
    s = CFG.window_size
    for facing, (dy, dx) in enumerate([(-1, 0), (0, 1), (1, 0), (0, -1)]):
        window = torch.zeros(s, s)
        window[s // 2 + 3 * dy, s // 2 + 3 * dx] = 1
        turned = window.flatten()[model.view.turn[facing]].view(s, s)
        assert turned[s // 2 - 3, s // 2] == 1
        back = turned.flatten()[model.view.turn_back[facing]].view(s, s)
        assert torch.equal(back, window)


def test_training_reduces_the_loss_and_ppo_accepts_joined_rollouts() -> None:
    torch.manual_seed(0)
    env = make_env(16)
    random = RandomPolicy(env.n_actions)
    recording = record_games(env, random, random, np.random.default_rng(0))
    model = WorldModel(CFG, channels=16, blocks=1, view_hidden=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(30):
        loss, _ = model.loss(*recording.take(torch.randint(len(recording), (64,))))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.6 * losses[0]

    cfg = PPOConfig(num_envs=32, num_minibatches=2, hidden_size=16)
    learner = ActorCritic(env.grid_shape, env.vector_size, env.n_actions, 16)
    first, second = (imagine_rollout(model, env, learner, random, False) for _ in range(2))
    rollout = join_rollouts(first, second)
    assert rollout.actions.shape == (CFG.max_steps, 2 * 16 * 2)
    advantages, returns = compute_gae(
        rollout.rewards, rollout.values, rollout.dones, torch.zeros(64), 0.99, 0.95
    )
    metrics = ppo_update(
        learner, torch.optim.Adam(learner.parameters()), rollout, advantages, returns, cfg
    )
    assert all(np.isfinite(v) for v in metrics.values())


def test_long_boxes_are_rejected() -> None:
    with pytest.raises(ValueError, match="one cell wide"):
        WorldModel(EnvConfig(n_boxes=2, n_long_boxes=1))
