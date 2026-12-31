"""Measure how fast PPO self-play trains on this machine.

Usage:
    uv run python scripts/bench_ppo.py
    uv run python scripts/bench_ppo.py --num-envs 2048 8192 --envs-per-minibatch 128 --n-boxes 2

Runs a few training iterations without saving anything. The environment always runs on the
CPU, so its share of the time shows how much a faster GPU could still help.
"""

import argparse
import time

import torch

from wam_hide_and_seek.envs import BoxStatsEnv, EnvConfig, MapPool, VecHideAndSeek
from wam_hide_and_seek.ppo import (
    ActorCritic,
    CentralCritic,
    PPOConfig,
    collect_rollout,
    compute_gae,
    critic_update,
    critic_values,
    critic_vector,
    ppo_update,
)


def bench(env_cfg: EnvConfig, pool: MapPool, cfg: PPOConfig, iterations: int, device: str) -> dict:
    env_class = BoxStatsEnv if env_cfg.n_boxes else VecHideAndSeek
    env = env_class(env_cfg, cfg.num_envs, map_pool=pool, seed=0)
    learner, opponent = (
        ActorCritic(env.grid_shape, env.vector_size, env.n_actions, cfg.hidden_size).to(device)
        for _ in range(2)
    )
    optimizer = torch.optim.Adam(learner.parameters(), lr=cfg.learning_rate)
    critics = {}
    if cfg.central_critic:
        vector_size = critic_vector(env, env.reset()[1]).shape[1]
        for is_seeker, team_size in ((True, env_cfg.n_seekers), (False, env_cfg.n_hiders)):
            critic = CentralCritic(
                env.board_shape, vector_size, team_size * cfg.hidden_size, cfg.hidden_size
            ).to(device)
            critics[is_seeker] = critic, torch.optim.Adam(critic.parameters(), cfg.learning_rate)

    env_time = 0.0
    original = env.step

    def timed_step(actions):
        nonlocal env_time
        t0 = time.perf_counter()
        out = original(actions)
        env_time += time.perf_counter() - t0
        return out

    env.step = timed_step
    rollout_time = update_time = 0.0
    for i in range(iterations + 1):
        if i == 1:  # the first iteration is the warm-up
            env_time = rollout_time = update_time = 0.0
        t0 = time.perf_counter()
        is_seeker = i % 2 == 0
        rollout = collect_rollout(
            env, learner, opponent, is_seeker, device, record_critic_obs=cfg.central_critic
        )
        t1 = time.perf_counter()
        values = rollout.values
        if cfg.central_critic:
            critic, critic_optimizer = critics[is_seeker]
            values = critic_values(critic, rollout.critic_obs, values.shape[1])
        advantages, returns = compute_gae(
            rollout.rewards * cfg.reward_scale,
            values,
            rollout.dones,
            torch.zeros_like(rollout.values[-1]),
            cfg.gamma,
            cfg.gae_lambda,
        )
        ppo_update(learner, optimizer, rollout, advantages, returns, cfg)  # waits for the GPU
        if cfg.central_critic:
            critic_update(critic, critic_optimizer, rollout.critic_obs, returns, cfg)
        rollout_time += t1 - t0
        update_time += time.perf_counter() - t1

    total = rollout_time + update_time
    if device.startswith("cuda"):
        print(f"  peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        torch.cuda.reset_peak_memory_stats()
    return {
        "env_steps_per_s": iterations * cfg.num_envs * env_cfg.max_steps / total,
        "env": env_time / total,
        "acting": (rollout_time - env_time) / total,
        "update": update_time / total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-envs", type=int, nargs="+", default=[64, 512, 2048])
    parser.add_argument("--envs-per-minibatch", type=int, default=64)
    parser.add_argument("--n-seekers", type=int, default=EnvConfig().n_seekers)
    parser.add_argument("--n-hiders", type=int, default=EnvConfig().n_hiders)
    parser.add_argument(
        "--team-start-distance",
        type=int,
        help="start teammates at most this many steps apart instead of anywhere",
    )
    parser.add_argument("--n-boxes", type=int, default=0)
    parser.add_argument(
        "--n-long-boxes", type=int, default=0, help="how many of the boxes are long"
    )
    parser.add_argument("--long-box-length", type=int, default=EnvConfig().long_box_length)
    parser.add_argument(
        "--n-rooms",
        type=int,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="split the maps into rooms joined by doors instead of placing random walls",
    )
    parser.add_argument("--prep-steps", type=int, default=EnvConfig().prep_steps)
    parser.add_argument("--view-radius", type=int, default=EnvConfig().view_radius)
    parser.add_argument(
        "--view-angle",
        type=float,
        default=EnvConfig().view_angle,
        help="degrees seen around the facing direction (360: all around)",
    )
    parser.add_argument(
        "--central-critic",
        action="store_true",
        help="estimate advantages with a value network that sees the whole board",
    )
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.iterations < 1 or args.envs_per_minibatch < 1:
        parser.error("--iterations and --envs-per-minibatch must be >= 1")

    env_cfg = EnvConfig(
        n_seekers=args.n_seekers,
        n_hiders=args.n_hiders,
        team_start_distance=args.team_start_distance,
        n_boxes=args.n_boxes,
        n_long_boxes=args.n_long_boxes,
        long_box_length=args.long_box_length,
        n_rooms=tuple(args.n_rooms) if args.n_rooms else None,
        prep_steps=args.prep_steps,
        view_radius=args.view_radius,
        view_angle=args.view_angle,
    )
    pool = MapPool.generate(env_cfg, n_maps=300, seed=0)
    name = torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device
    print(f"device: {name}, boxes: {env_cfg.n_boxes} ({env_cfg.n_long_boxes} long)")
    header = ("num_envs", "minibatches", "env-steps/s", "env", "acting", "update", "100M steps")
    print("{:>9} {:>12} {:>12} {:>6} {:>7} {:>7} {:>11}".format(*header))
    for n in args.num_envs:
        cfg = PPOConfig(
            num_envs=n,
            num_minibatches=max(1, n // args.envs_per_minibatch),
            central_critic=args.central_critic,
        )
        r = bench(env_cfg, pool, cfg, args.iterations, args.device)
        print(
            f"{n:>9} {cfg.num_minibatches:>12} {r['env_steps_per_s']:>12,.0f} {r['env']:>6.0%} "
            f"{r['acting']:>7.0%} {r['update']:>7.0%} {1e8 / r['env_steps_per_s'] / 3600:>9.1f} h",
            flush=True,
        )


if __name__ == "__main__":
    main()
