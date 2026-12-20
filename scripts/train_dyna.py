"""Train one team from scratch against a fixed opponent, partly inside the world model.

This is the response calculation of Dyna-PSRO (arXiv 2305.14223, section 3.2) with PPO:

* warm start: the first --warm-steps steps are played in the world model only,
* then --real-steps steps in the real game, where --imagined-fraction of every batch may
  still come from the world model.

Usage:
    # 1 and 4: PPO only. The first half of the curve is condition 1.
    uv run python scripts/train_dyna.py output/team_250M --run-name ppo_seed0 --real-steps 60e6
    # 2: warm start
    uv run python scripts/train_dyna.py output/team_250M --run-name warm_seed0 \
        --world-model output/world_model/world_model.pt --warm-steps 30e6 --real-steps 30e6
    # 3: warm start and 25% imagined games afterwards
    ... --imagined-fraction 0.25

Batches always hold --num-envs games, so an update costs the same in every condition. Every
evaluation plays real games on maps unseen in training and is written to
output/<run-name>/evals.csv. The same command with --resume continues a stopped run.
The checkpoint can be read by evaluate.py and record_policies.py.
"""

import argparse
import csv
import dataclasses
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from wam_hide_and_seek.envs import BoxStatsEnv, EnvConfig, MapPool, VecHideAndSeek
from wam_hide_and_seek.evaluation import EVAL_MAP_SEED, ROLES, load_run, play_match
from wam_hide_and_seek.ppo import (
    ActorCritic,
    PPOConfig,
    collect_rollout,
    compute_gae,
    load_checkpoint,
    ppo_update,
    save_checkpoint,
)
from wam_hide_and_seek.world_model import WorldModel, imagine_rollout, join_rollouts


def steps(text: str) -> int:
    return int(float(text))


def load_world_model(path: Path, env_cfg: EnvConfig, device: str) -> WorldModel:
    saved = torch.load(path, map_location=device, weights_only=True)
    if EnvConfig(**saved["env_cfg"]) != env_cfg:
        raise ValueError(f"{path} was trained with other environment settings")
    model = WorldModel(env_cfg, **saved["sizes"]).to(device).eval()
    model.load_state_dict(saved["model"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("opponent_run", type=Path, help="run whose final policy is the opponent")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--role", choices=ROLES, default="hider", help="team that learns")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--world-model", type=Path, help="world_model.pt")
    parser.add_argument("--warm-steps", type=steps, default=0, help="imagined steps at the start")
    parser.add_argument("--real-steps", type=steps, default=30_000_000)
    parser.add_argument(
        "--imagined-fraction",
        type=float,
        default=0.0,
        help="share of imagined games in the batches after the warm start",
    )
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--n-maps", type=int, default=1000)
    parser.add_argument("--eval-steps", type=steps, default=2_000_000, help="steps between evals")
    parser.add_argument("--eval-episodes", type=int, default=1024)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-minutes", type=float, default=5.0)
    parser.add_argument("--resume", action="store_true", help="continue from the run's checkpoint")
    args = parser.parse_args()
    if not 0 <= args.imagined_fraction < 1:
        parser.error("--imagined-fraction must be in [0, 1)")
    if (args.warm_steps or args.imagined_fraction) and args.world_model is None:
        parser.error("imagined games need --world-model")

    run_dir = Path("output") / args.run_name
    checkpoint_path = run_dir / "checkpoint.pt"
    if not args.resume and checkpoint_path.exists():
        parser.error(f"{run_dir} already exists; pass --resume to continue it")

    device, seed = args.device, args.seed
    torch.manual_seed(seed)
    env_cfg, policies = load_run(args.opponent_run, device=device)
    other_role = next(role for role in ROLES if role != args.role)
    opponent = next(iter(policies[other_role].values())).eval()
    is_seeker = args.role == "seeker"
    cfg = PPOConfig(
        num_envs=args.num_envs,
        num_minibatches=args.num_minibatches,
        total_env_steps=args.warm_steps + args.real_steps,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
    )

    imagined_envs = round(args.num_envs * args.imagined_fraction)
    real_envs = args.num_envs - imagined_envs
    pool = MapPool.generate(env_cfg, args.n_maps, seed=seed)
    env = BoxStatsEnv(env_cfg, real_envs, map_pool=pool, seed=seed)
    model, starts, warm_starts = None, None, None
    if args.world_model:
        model = load_world_model(args.world_model, env_cfg, device)
        # Only their first states are used.
        warm_starts = VecHideAndSeek(env_cfg, args.num_envs, map_pool=pool, seed=seed + 10_000)
        if imagined_envs:
            starts = VecHideAndSeek(env_cfg, imagined_envs, map_pool=pool, seed=seed + 20_000)
    eval_pool = MapPool.generate(env_cfg, 300, seed=EVAL_MAP_SEED)

    learner = ActorCritic(env.grid_shape, env.vector_size, env.n_actions, cfg.hidden_size)
    learner.to(device)
    optimizer = torch.optim.Adam(learner.parameters(), lr=cfg.learning_rate)
    warm_iterations = args.warm_steps // (args.num_envs * env_cfg.max_steps)
    total = warm_iterations + max(1, args.real_steps // (real_envs * env_cfg.max_steps))
    eval_interval = max(1, args.eval_steps // (args.num_envs * env_cfg.max_steps))

    unchecked = {"resume", "device", "checkpoint_minutes", "opponent_run", "world_model"}
    settings = {k: v for k, v in vars(args).items() if k not in unchecked}
    start, evals = 0, []
    if args.resume:
        ckpt = load_checkpoint(checkpoint_path, device)
        if ckpt["settings"] != settings:
            raise ValueError(f"{run_dir} was trained with other settings: {ckpt['settings']}")
        start, evals = ckpt["iteration"], ckpt["evals"]
        learner.load_state_dict(ckpt["policies"][args.role])
        optimizer.load_state_dict(ckpt["optimizer"])
        # Random streams are not restored: start new ones instead of replaying old maps.
        torch.manual_seed(seed + 100_000 + start)
        for k, e in enumerate((env, warm_starts, starts)):
            if e is not None:
                e.reset(seed=seed + 100_000 * (k + 1) + start)
        print(f"resumed from iteration {start}")

    def save(iteration: int) -> None:
        state = {
            "iteration": iteration,
            "policies": {args.role: learner.state_dict(), other_role: opponent.state_dict()},
            "pools": {role: [] for role in ROLES},
            "optimizer": optimizer.state_dict(),
            "cfg": dataclasses.asdict(cfg),
            "env_cfg": dataclasses.asdict(env_cfg),
            "settings": settings,
            "evals": evals,
        }
        save_checkpoint(checkpoint_path, state)

    def count(iteration: int) -> tuple[int, int]:
        """Real and imagined steps after ``iteration`` iterations."""
        after = max(0, iteration - warm_iterations)
        real = after * real_envs
        imagined = min(iteration, warm_iterations) * args.num_envs + after * imagined_envs
        return real * env_cfg.max_steps, imagined * env_cfg.max_steps

    def evaluate(iteration: int, writer: SummaryWriter) -> None:
        pair = (learner, opponent) if is_seeker else (opponent, learner)
        result = play_match(*pair, env_cfg, eval_pool, args.eval_episodes, seed=0, device=device)
        real, imagined = count(iteration)
        sign = 1 if is_seeker else -1
        row = {
            "iteration": iteration,
            "real_steps": real,
            "imagined_steps": imagined,
            "mean_return": sign * result.mean_return,
            "return_stderr": result.return_stderr,
            "seen_rate": result.seen_rate,
            **result.box_stats,
        }
        evals.append(row)
        for name, value in row.items():
            writer.add_scalar(f"eval/{name}", value, real + imagined)
        with (run_dir / "evals.csv").open("w", newline="", encoding="utf-8") as f:
            table = csv.DictWriter(f, row)
            table.writeheader()
            table.writerows(evals)
        print(
            f"[{iteration}/{total}] real {real / 1e6:.1f}M, imagined {imagined / 1e6:.1f}M: "
            f"return {row['mean_return']:+.1f} +- {row['return_stderr']:.1f}, "
            f"hiders seen {row['seen_rate']:.1%}",
            flush=True,
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    last_save = time.monotonic()
    with SummaryWriter(run_dir) as writer:
        if not evals:
            evaluate(0, writer)
        for iteration in range(start, total):
            began = time.perf_counter()
            players = (learner, opponent, is_seeker, device)
            returns_of = {}
            if iteration < warm_iterations:
                rollout = imagine_rollout(model, warm_starts, *players)
                returns_of["imagined"] = rollout.rewards.sum(dim=0).mean().item()
            else:
                rollout = collect_rollout(env, *players)
                returns_of["real"] = rollout.rewards.sum(dim=0).mean().item()
                if starts is not None:
                    imagined = imagine_rollout(model, starts, *players)
                    returns_of["imagined"] = imagined.rewards.sum(dim=0).mean().item()
                    rollout = join_rollouts(rollout, imagined)
                    del imagined
            played = time.perf_counter()
            advantages, returns = compute_gae(
                rollout.rewards * cfg.reward_scale,
                rollout.values,
                rollout.dones,
                torch.zeros_like(rollout.values[-1]),
                cfg.gamma,
                cfg.gae_lambda,
            )
            metrics = ppo_update(learner, optimizer, rollout, advantages, returns, cfg)
            del rollout
            ended = time.perf_counter()

            done = iteration + 1
            x = sum(count(done))
            for name, value in metrics.items():
                writer.add_scalar(f"{args.role}/{name}", value, x)
            for name, value in returns_of.items():
                writer.add_scalar(f"train/{name}_return", value, x)
            if iteration >= warm_iterations:
                for name, values in env.episode_stats.items():
                    writer.add_scalar(f"box/{name}", values.mean(), x)
            writer.add_scalar("time/play", played - began, x)
            writer.add_scalar("time/update", ended - played, x)
            if iteration - start < 3 or done == warm_iterations + 1:
                print(
                    f"iteration {done}: {played - began:.1f} s play, {ended - played:.1f} s update"
                )

            if done % eval_interval == 0 or done in (warm_iterations, total):
                evaluate(done, writer)
            if time.monotonic() - last_save > args.checkpoint_minutes * 60:
                save(done)
                last_save = time.monotonic()
        save(max(start, total))


if __name__ == "__main__":
    main()
