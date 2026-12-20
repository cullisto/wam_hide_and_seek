"""Train seeker and hider with PPO self-play (experiment E1).

Usage:
    uv run python scripts/train_ppo.py --run-name e1_seed0 --seed 0
    uv run python scripts/train_ppo.py --run-name e1_seed0 --seed 0 --resume
    uv run python scripts/train_ppo.py --run-name boxes_seed0 --seed 0 --n-boxes 2
    uv run python scripts/train_ppo.py --run-name critic_seed0 --seed 0 --central-critic

Logs (TensorBoard) and the checkpoint go to output/<run-name>/. In games with boxes the logs
also show how boxes are used (``box/...``, see envs/box_stats.py). With --central-critic
``explained_variance`` tells how well the critic predicts the returns, and
``local_explained_variance`` the same for the value head of the policy.
"""

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from wam_hide_and_seek.envs import BoxStatsEnv, EnvConfig, MapPool, VecHideAndSeek
from wam_hide_and_seek.ppo import (
    ActorCritic,
    CentralCritic,
    OpponentPool,
    PPOConfig,
    collect_rollout,
    compute_gae,
    critic_update,
    critic_values,
    critic_vector,
    explained_variance,
    load_checkpoint,
    ppo_update,
    save_checkpoint,
)

ROLES = ("seeker", "hider")
OTHER = {"seeker": "hider", "hider": "seeker"}


def train(
    cfg: PPOConfig,
    env_cfg: EnvConfig,
    run_dir: Path,
    seed: int = 0,
    n_maps: int = 1000,
    device: str = "cpu",
    checkpoint_minutes: float = 5.0,
    resume: bool = False,
) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env_class = BoxStatsEnv if env_cfg.n_boxes else VecHideAndSeek
    env = env_class(
        env_cfg, cfg.num_envs, map_pool=MapPool.generate(env_cfg, n_maps, seed=seed), seed=seed
    )

    policies = {
        role: ActorCritic(env.grid_shape, env.vector_size, env.n_actions, cfg.hidden_size).to(
            device
        )
        for role in ROLES
    }
    optimizers = {
        role: torch.optim.Adam(policies[role].parameters(), lr=cfg.learning_rate) for role in ROLES
    }
    pools = {role: OpponentPool(cfg.pool_size, cfg.latest_prob) for role in ROLES}
    critics, critic_optimizers = {}, {}
    if cfg.central_critic:
        vector_size = critic_vector(env, env.reset()[1]).shape[1]
        team_size = {"seeker": env_cfg.n_seekers, "hider": env_cfg.n_hiders}
        for role in ROLES:
            state_size = team_size[role] * cfg.hidden_size
            critics[role] = CentralCritic(
                env.board_shape, vector_size, state_size, cfg.hidden_size
            ).to(device)
            critic_optimizers[role] = torch.optim.Adam(
                critics[role].parameters(), lr=cfg.learning_rate
            )

    checkpoint_path = run_dir / "checkpoint.pt"
    start = 0
    if resume:
        ckpt = load_checkpoint(checkpoint_path, device)
        if EnvConfig(**ckpt["env_cfg"]) != env_cfg:
            raise ValueError(f"{run_dir} was trained with other settings: {ckpt['env_cfg']}")
        # Only the length of the run may change: iterations are counted in batches of num_envs,
        # and the optimizer state brings its old learning rate with it.
        old_cfg = PPOConfig(**ckpt["cfg"] | {"total_env_steps": cfg.total_env_steps})
        if old_cfg != cfg:
            raise ValueError(f"{run_dir} was trained with other settings: {ckpt['cfg']}")
        start = ckpt["iteration"]
        for role in ROLES:
            policies[role].load_state_dict(ckpt["policies"][role])
            optimizers[role].load_state_dict(ckpt["optimizers"][role])
            pools[role].snapshots = ckpt["pools"][role]
            if cfg.central_critic:
                critics[role].load_state_dict(ckpt["critics"][role])
                critic_optimizers[role].load_state_dict(ckpt["critic_optimizers"][role])
        # Random streams are not restored: start new ones instead of replaying old maps.
        rng = np.random.default_rng([seed, start])
        torch.manual_seed(seed + start)
        env.reset(seed=seed + start)
        print(f"resumed from iteration {start}")

    def save(iteration: int) -> None:
        state = {
            "iteration": iteration,
            "policies": {role: policies[role].state_dict() for role in ROLES},
            "optimizers": {role: optimizers[role].state_dict() for role in ROLES},
            "pools": {role: pools[role].snapshots for role in ROLES},
            "cfg": dataclasses.asdict(cfg),
            "env_cfg": dataclasses.asdict(env_cfg),
        }
        if cfg.central_critic:
            state["critics"] = {role: critics[role].state_dict() for role in ROLES}
            state["critic_optimizers"] = {
                role: critic_optimizers[role].state_dict() for role in ROLES
            }
        save_checkpoint(checkpoint_path, state)

    # Each iteration plays one batch of episodes per role.
    steps_per_iteration = len(ROLES) * cfg.num_envs * env_cfg.max_steps
    num_iterations = max(1, cfg.total_env_steps // steps_per_iteration)
    last_save = time.monotonic()

    with SummaryWriter(run_dir) as writer:
        for iteration in range(start, num_iterations):
            began = time.perf_counter()
            env_steps = (iteration + 1) * steps_per_iteration
            box_stats = []
            for role in ROLES:
                policy = policies[role]
                opponent = pools[OTHER[role]].sample(policies[OTHER[role]], rng)
                rollout = collect_rollout(
                    env, policy, opponent, role == "seeker", device, cfg.central_critic
                )
                if env_cfg.n_boxes:
                    box_stats.append({k: v.mean() for k, v in env.episode_stats.items()})
                values = rollout.values
                if cfg.central_critic:
                    num_agents = rollout.values.shape[1]
                    values = critic_values(critics[role], rollout.critic_obs, num_agents)
                rewards = rollout.rewards * cfg.reward_scale
                # A rollout ends with its episodes, so there is nothing to bootstrap from.
                last_value = torch.zeros_like(values[-1])
                advantages, returns = compute_gae(
                    rewards, values, rollout.dones, last_value, cfg.gamma, cfg.gae_lambda
                )
                # The value head of the policy is trained in any case: it shapes the features
                # the policy shares with it, which the critic should not change.
                metrics = ppo_update(policy, optimizers[role], rollout, advantages, returns, cfg)
                if cfg.central_critic:
                    metrics |= critic_update(
                        critics[role], critic_optimizers[role], rollout.critic_obs, returns, cfg
                    )
                    # With lambda = 1 the values cancel out: the discounted sums of rewards.
                    _, true_returns = compute_gae(
                        rewards, values, rollout.dones, last_value, cfg.gamma, 1.0
                    )
                    metrics["explained_variance"] = explained_variance(values, true_returns)
                    metrics["local_explained_variance"] = explained_variance(
                        rollout.values, true_returns
                    )
                # Unscaled, so runs with different reward scales stay comparable.
                metrics["episode_return"] = rollout.rewards.sum(dim=0).mean().item()
                for name, value in metrics.items():
                    writer.add_scalar(f"{role}/{name}", value, env_steps)
            if box_stats:
                for name in box_stats[0]:
                    mean = np.mean([stats[name] for stats in box_stats])
                    writer.add_scalar(f"box/{name}", mean, env_steps)

            if (iteration + 1) % cfg.snapshot_interval == 0:
                for role in ROLES:
                    pools[role].add(policies[role])
            speed = steps_per_iteration / (time.perf_counter() - began)
            writer.add_scalar("env_steps_per_s", speed, env_steps)
            if time.monotonic() - last_save > checkpoint_minutes * 60:
                save(iteration + 1)
                last_save = time.monotonic()
                print(
                    f"saved at {env_steps / 1e6:.1f}M of {cfg.total_env_steps / 1e6:.1f}M steps, "
                    f"{speed:,.0f} steps/s",
                    flush=True,
                )
        save(max(start, num_iterations))


def main() -> None:
    defaults = PPOConfig()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int, default=0)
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
    parser.add_argument("--num-envs", type=int, default=defaults.num_envs)
    parser.add_argument("--total-env-steps", type=int, default=defaults.total_env_steps)
    parser.add_argument("--num-minibatches", type=int, default=defaults.num_minibatches)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--entropy-coef", type=float, default=defaults.entropy_coef)
    parser.add_argument("--gamma", type=float, default=defaults.gamma, help="discount factor")
    parser.add_argument(
        "--snapshot-interval",
        type=int,
        default=defaults.snapshot_interval,
        help="iterations between past opponents; use fewer with more environments",
    )
    parser.add_argument(
        "--central-critic",
        action="store_true",
        help="estimate advantages with a value network that sees the whole board",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-minutes", type=float, default=5.0)
    parser.add_argument("--resume", action="store_true", help="continue from the run's checkpoint")
    args = parser.parse_args()

    run_dir = Path("output") / args.run_name
    if (run_dir / "checkpoint.pt").exists() and not args.resume:
        parser.error(f"{run_dir} already has a checkpoint; pass --resume or use another --run-name")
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
    cfg = PPOConfig(
        num_envs=args.num_envs,
        total_env_steps=args.total_env_steps,
        num_minibatches=args.num_minibatches,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        gamma=args.gamma,
        snapshot_interval=args.snapshot_interval,
        central_critic=args.central_critic,
    )
    train(
        cfg,
        env_cfg,
        run_dir,
        seed=args.seed,
        device=args.device,
        checkpoint_minutes=args.checkpoint_minutes,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
