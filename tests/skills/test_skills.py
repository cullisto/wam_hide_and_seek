"""CPU checks for board alignment, skill learning and batched search."""

from io import BytesIO

import numpy as np
import pytest
import torch

from wam_hide_and_seek.envs import EnvConfig, MapPool, VecHideAndSeek
from wam_hide_and_seek.ppo import ActorCritic
from wam_hide_and_seek.skills import (
    ChunkSampler,
    PrepEpisodes,
    SkillProposer,
    SkillVAE,
    chunk_change,
    collect_prep_episodes,
    duplicate_idle,
    episodes_from_actions,
    render,
    render_env,
)


@pytest.fixture(scope="module", autouse=True)
def small_batches():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        yield
    torch.set_num_threads(before)


@pytest.fixture
def env():
    cfg = EnvConfig(
        n_seekers=2,
        n_hiders=2,
        n_boxes=6,
        n_long_boxes=2,
        prep_steps=8,
        max_steps=16,
        n_rooms=(1, 4),
    )
    env = VecHideAndSeek(cfg, 4, MapPool.generate(cfg, 5, seed=0), seed=7)
    env.reset()
    return env


def test_board(env):
    s = env.state
    s.box_locked[:, 1] = True
    s.held[:, 2] = 0
    s.t[:] = np.arange(4)
    agents = np.array([2, 3, 0, 1])
    grid, vector = render_env(env, agents)
    args = [s.walls, s.pos, s.facing, s.box_pos, s.box_shape, s.box_locked, s.held, s.t, agents]
    direct = render(env.cfg, *map(torch.as_tensor, args))
    torch.testing.assert_close((grid, vector), direct)
    expected = np.zeros_like(grid.numpy())
    expected[:, 0] = s.walls
    for b, i in enumerate(agents):
        for j, (y, x) in enumerate(s.pos[b]):
            channel = 1 if j == i else 2 if env.is_seeker[i] == env.is_seeker[j] else 3
            expected[b, channel, y, x] = 1
        for k, (y, x) in zip(env.cell_box, env.box_cells(s.box_pos, s.box_shape)[b], strict=True):
            expected[b, 4 + int(s.box_locked[b, k]), y, x] = 1
            expected[b, 6, y, x] = s.held[b, i] == k
        np.testing.assert_array_equal(
            vector[b], [*np.eye(4)[s.facing[b, i]], s.held[b, i] >= 0, b / 8]
        )
    np.testing.assert_array_equal(expected, grid)
    assert grid.dtype == vector.dtype == torch.float32


def test_replay(env):
    starts = {k: v.copy() for k, v in vars(env.state).items()}
    actions = np.random.default_rng(1).integers(7, size=(4, 8, 2))
    e = episodes_from_actions(env.cfg, env.map_pool, starts, actions, 9)
    np.testing.assert_array_equal(e.actions[:, :, 2:], actions)
    for t in range(9):
        for key in ("pos", "facing", "box_pos", "box_locked", "held"):
            np.testing.assert_array_equal(getattr(e, key)[:, t], getattr(env.state, key))
        if t < 8:
            env.step(np.pad(actions[:, t], ((0, 0), (2, 0))))
    path = BytesIO()
    e.save(path)
    path.seek(0)
    restored = PrepEpisodes.load(path)
    for key, value in vars(e).items():
        np.testing.assert_array_equal(getattr(restored, key), value)


@pytest.mark.parametrize("source", ["random", "policy"])
def test_collection(env, source):
    policy = ActorCritic(env.grid_shape, env.vector_size, 7, 16)
    e = collect_prep_episodes(env.cfg, env.map_pool, 5, source, policy, batch=3)
    assert e.actions.shape == (5, 8, 4) and e.pos.shape == (5, 9, 4, 2)
    assert e.box_pos.shape == (5, 9, 6, 2) and e.held.shape == (5, 9, 4)
    assert not e.actions[:, :, :2].any()
    assert (e.pos[:, :, :2] == e.pos[:, :1, :2]).all()
    assert e.actions.dtype == e.pos.dtype == np.int8
    assert e.actions[:, :, 2:].any()


def test_sampler(env):
    e = collect_prep_episodes(env.cfg, env.map_pool, 2, "random")
    e.source[:] = [0, 1]
    e.actions[:] = 0
    e.actions[0, :, 2:] = np.arange(8)[:, None] % 7
    e.actions[1, :, 2:] = 6
    for x in (e.box_pos, e.pos, e.box_locked):
        x[:] = x[:, :1]
    e.box_pos[0, -1, 0] += 1
    e.box_locked[0, -1, :2] = True
    e.pos[0, -1, :3] += 1
    change = chunk_change(e, 3)
    assert change.shape == (2, 6) and change.dtype == np.float32
    assert change.sum() == change[0, -1] == 4
    assert (ChunkSampler(e, 3, {1: 1}).sample(32)[2] == 6).all()
    rates = []
    for alpha in (0, 2):
        grid, v, a = ChunkSampler(e, 3, {0: 1}, alpha).sample(512)
        assert grid.shape == (512, 3, 7, 16, 16) and v.shape == (512, 3, 6)
        assert a.dtype == torch.long and a.shape == (512, 3)
        assert torch.equal(a, (v[:, :, 5] * 8).long() % 7)
        rates.append((a[:, 0] == 5).float().mean())
    assert rates[0] < 0.3 and rates[1] > 0.8


def test_duplicate_idle(env):
    e = collect_prep_episodes(env.cfg, env.map_pool, 1, "random")
    # Hiders act in steps 0-1 and then stand still: the state after step 1 never changes.
    e.actions[:, 2:, 2:] = 0
    for x in (e.pos, e.facing, e.box_pos, e.box_locked, e.held):
        x[:, 3:] = x[:, 2:3]
    duplicate = duplicate_idle(e, 3)
    # Windows start at 0..5; idle ones start at 2..5, and only 2 is kept.
    assert duplicate.tolist() == [[False, False, False, True, True, True]]
    sampler = ChunkSampler(e, 3, dedupe_idle=True)
    starts = set((sampler.sample(256)[1][:, 0, 5] * 8).round().long().tolist())
    assert starts == {0, 1, 2}


@pytest.mark.parametrize("latent", ["gaussian", "fsq"])
def test_learning(env, latent):
    torch.manual_seed(0)
    e = collect_prep_episodes(env.cfg, env.map_pool, 4, "random")
    batch = ChunkSampler(e, 4).sample(4)
    model = SkillVAE(7, 6, 7, 4, hidden=32, latent=latent)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    terms = model.loss(*batch)
    initial = terms["loss"].item()
    terms["prior_ce" if latent == "fsq" else "prior_kl"].backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert model.posterior_head.weight.grad is None
    assert model.prior_head[-1].weight.grad is not None
    for _ in range(150):
        optimizer.zero_grad()
        loss = model.loss(*batch)["loss"]
        loss.backward()
        optimizer.step()
    assert loss.item() < initial * 0.8
    for mode in ("posterior_mean", "prior_mean", "zero"):
        assert 0 <= model.accuracy(*batch, mode) <= 1
    path = BytesIO()
    model.save(path)
    path.seek(0)
    copy = SkillVAE.load(path)
    assert copy.config == model.config
    torch.testing.assert_close(copy.state_dict(), model.state_dict())


def test_codes(env):
    model = SkillVAE(7, 6, 7, hidden=16, latent="fsq", fsq_levels=(3, 5, 7))
    with pytest.raises(ValueError):
        SkillVAE(7, 6, 7, latent="fsq", fsq_levels=(4,))
    indices = torch.arange(105)
    assert torch.equal(model.code_index(model.code_vector(indices)), indices)
    batch = ChunkSampler(collect_prep_episodes(env.cfg, env.map_pool, 4, "random"), 8).sample(8)
    grid, v, _ = batch
    for z in [model.posterior(*batch), model.prior_sample(grid[:, 0], v[:, 0], 0.7)]:
        assert z.shape == (8, 3) and z.abs().max() <= 1
        assert torch.equal(model.code_vector(model.code_index(z)), z)
    model.loss(*batch)["recon"].backward()
    assert model.gru.weight_ih_l0.grad.abs().sum() > 0
    usage = model.code_usage(*batch)
    assert 1 <= usage["perplexity"] <= usage["n_used"] + 1e-5


@pytest.mark.parametrize("latent", ["fsq", "gaussian"])
def test_search(env, latent, monkeypatch):
    model = SkillVAE(7, 6, 7, hidden=16, latent=latent)
    original = model.prior_sample
    calls = []

    def sample(g, v, temp):
        calls.append(len(g))
        return original(g, v, temp)

    monkeypatch.setattr(model, "prior_sample", sample)
    with torch.no_grad():
        model.decoder[-1].weight.zero_()
        model.decoder[-1].bias.copy_(torch.arange(7))
    proposer = SkillProposer(model, 3, sample_actions=False)
    proposer.reset(4)
    for step in range(4):
        a = proposer.act(env)
        assert a.shape == (4, 2) and a.dtype == np.int64 and (a == 6).all()
        if step == 0:
            first = proposer.z.clone()
        if step < 3:
            assert torch.equal(first, proposer.z)
        env.step(np.pad(a, ((0, 0), (2, 0))))
    assert calls == [8, 8]
    old = proposer.z.clone()
    index = np.array([1, 0, 0, 2])
    proposer.reorder(index)
    assert torch.equal(proposer.z, old[index])
    if latent == "fsq":
        assert torch.equal(proposer.code_indices, model.code_index(old[index]))
    proposer.p_primitive = 1
    rng = np.random.default_rng(0)
    draws = np.stack([proposer.act(env, rng) for _ in range(160)])
    counts = np.bincount(draws.ravel())
    assert len(counts) == 7 and np.all(abs(counts - draws.size / 7) < 45)
    assert torch.equal(proposer.z, old[index])
