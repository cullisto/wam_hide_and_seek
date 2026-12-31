import warnings

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test, parallel_seed_test

from wam_hide_and_seek.envs import (
    Action,
    EnvConfig,
    HideAndSeekParallelEnv,
    MapPool,
    VecHideAndSeek,
    parallel_env,
)


@pytest.fixture(scope="module")
def pool() -> MapPool:
    return MapPool.generate(EnvConfig(), n_maps=50, seed=0)


CONFIGS = [
    EnvConfig(),
    EnvConfig(n_seekers=2, n_hiders=2, view_angle=120.0),
    EnvConfig(n_boxes=2),
    EnvConfig(n_boxes=3, n_long_boxes=2),
]


@pytest.mark.parametrize("cfg", CONFIGS, ids=["1v1", "2v2-cone", "boxes", "long-boxes"])
def test_parallel_api(cfg: EnvConfig, pool: MapPool) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the API test reports many problems as warnings
        parallel_api_test(HideAndSeekParallelEnv(cfg, map_pool=pool), num_cycles=200)


def test_seeding_is_reproducible() -> None:
    parallel_seed_test(lambda: parallel_env(n_maps=20), num_cycles=200)


def test_matches_batched_env(pool: MapPool) -> None:
    cfg = EnvConfig(max_steps=30, prep_steps=5)
    single = HideAndSeekParallelEnv(cfg, map_pool=pool)
    batched = VecHideAndSeek(cfg, num_envs=1, map_pool=pool)
    obs, _ = single.reset(seed=7)
    b_obs, _ = batched.reset(seed=7)
    rng = np.random.default_rng(0)
    for _ in range(cfg.max_steps):
        for i, agent in enumerate(single.possible_agents):
            assert single.observation_space(agent).contains(obs[agent])
            assert np.array_equal(obs[agent]["grid"], b_obs["grid"][0, i])
            assert np.array_equal(obs[agent]["vector"], b_obs["vector"][0, i])
        acts = rng.integers(0, 5, size=2)
        obs, rew, term, trunc, _ = single.step(dict(zip(single.agents, acts, strict=True)))
        b_obs, b_rew, b_term, b_trunc, b_info = batched.step(acts[None])
        b_obs = b_info.get("final_obs", b_obs)  # the wrapper returns the last observation
        assert list(rew.values()) == b_rew[0].tolist()
        assert list(term.values()) == b_term[0].tolist()
        assert list(trunc.values()) == b_trunc[0].tolist()
    assert single.agents == []


def test_episode_end(pool: MapPool) -> None:
    cfg = EnvConfig(max_steps=3, prep_steps=0)
    env = HideAndSeekParallelEnv(cfg, map_pool=pool)
    env.reset(seed=0)
    stay = dict.fromkeys(env.possible_agents, Action.STAY)
    for _ in range(3):
        obs, rew, term, trunc, infos = env.step(stay)
    # The last step still reports both agents, then nobody is left.
    assert set(obs) == set(rew) == set(trunc) == set(infos) == set(env.possible_agents)
    assert all(trunc.values()) and not any(term.values())
    assert env.agents == []
    assert obs["seeker_0"]["vector"][1] == 0.0  # time_left of the finished episode
    assert infos["seeker_0"]["t"] == 3
    # state() describes the finished episode, not the one the batched env started.
    seeker_channel = env.state()[1]
    assert np.argwhere(seeker_channel).tolist() == [infos["seeker_0"]["pos"].tolist()]
    with pytest.raises(RuntimeError):
        env.step(stay)
    env.reset()
    assert env.agents == env.possible_agents


def test_state_layout(pool: MapPool) -> None:
    env = HideAndSeekParallelEnv(map_pool=pool)
    _, infos = env.reset(seed=1)
    state = env.state()
    assert env.state_space.contains(state)
    walls, seekers, hiders = state
    assert np.array_equal(walls.astype(bool), pool.walls[infos["hider_0"]["map_idx"]])
    assert np.argwhere(seekers).tolist() == [infos["seeker_0"]["pos"].tolist()]
    assert np.argwhere(hiders).tolist() == [infos["hider_0"]["pos"].tolist()]


def test_step_requires_actions_for_all_agents(pool: MapPool) -> None:
    env = HideAndSeekParallelEnv(map_pool=pool)
    with pytest.raises(RuntimeError):
        env.step({"seeker_0": 0, "hider_0": 0})  # not reset yet
    env.reset()
    with pytest.raises(ValueError):
        env.step({"seeker_0": 0})
    with pytest.raises(ValueError):
        env.step({"seeker_0": 0, "hider_0": 0, "hider_1": 0})
