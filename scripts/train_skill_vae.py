"""Train a preparation skill model from PPO, random and search trajectories.

Usage:
    python scripts/train_skill_vae.py --run runs/ppo --out runs/skills
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from wam_hide_and_seek import evaluation
from wam_hide_and_seek.envs import MapPool
from wam_hide_and_seek.skills import (
    BOARD_CHANNELS,
    BOARD_VECTOR,
    SOURCE_TAGS,
    ChunkSampler,
    PrepEpisodes,
    SkillVAE,
    chunk_change,
    collect_prep_episodes,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy-episodes", type=int, default=20000)
    parser.add_argument("--random-episodes", type=int, default=20000)
    parser.add_argument("--policy-temperature", type=float, default=1.0)
    parser.add_argument("--demos", nargs="+", default=[], metavar="TAG=PATH")
    parser.add_argument(
        "--weights", nargs="+", metavar="TAG=W", help="Unlisted sources get zero weight"
    )
    parser.add_argument("--priority-alpha", type=float, default=1.0)
    parser.add_argument("--priority-eps", type=float, default=0.5)
    parser.add_argument(
        "--dedupe-idle",
        action="store_true",
        help="Train on only the first of consecutive identical idle windows",
    )
    parser.add_argument("--reuse-data", action="store_true")
    parser.add_argument(
        "--init", type=Path, help="Continue from a saved skill_vae.pt (its settings are kept)"
    )
    parser.add_argument("--latent", choices=["fsq", "gaussian"], default="fsq")
    parser.add_argument(
        "--fsq-levels", type=lambda s: tuple(map(int, s.split(","))), default="5,5,5"
    )
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--z-dim", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-every", type=int, default=500)
    return parser.parse_args()


def datasets(args, cfg, policy):
    """Build independent train and validation sets keyed by source name."""
    train, val = {}, {}
    for split, target, seed in [("train", train, 0), ("val", val, evaluation.EVAL_MAP_SEED)]:
        pool = None
        for name, count in [("policy", args.policy_episodes), ("random", args.random_episodes)]:
            if not count:
                continue
            path = args.out / f"{name}_{split}.npz"
            n = count if split == "train" else max(1, count // 10)
            if args.reuse_data and path.exists():
                episodes = PrepEpisodes.load(path)
                if len(episodes.source) != n:
                    raise ValueError(f"Expected {n} episodes in {path}")
            else:
                if pool is None:
                    pool = MapPool.generate(cfg, 1000, seed=seed)
                episodes = collect_prep_episodes(
                    cfg,
                    pool,
                    n,
                    name,
                    policy,
                    args.policy_temperature,
                    seed=seed + SOURCE_TAGS[name],
                    device=args.device,
                )
                episodes.save(path)
            target[name] = episodes

    tags = SOURCE_TAGS.copy()
    for item in args.demos:
        name, path = item.split("=", 1)
        if name in tags or not name:
            raise ValueError(f"Duplicate or empty source {name}")
        tags[name] = len(tags)
        episodes = PrepEpisodes.load(path)
        episodes.source.fill(tags[name])
        order = np.random.default_rng(0).permutation(len(episodes.source))
        if len(order) < 2:
            raise ValueError(f"{name} needs at least two episodes for a holdout")
        cut = max(1, len(order) // 10)
        train[name] = episodes.select(order[cut:])
        val[name] = episodes.select(order[:cut])

    for episodes in [*train.values(), *val.values()]:
        geometry = episodes.config()
        for field in (
            "grid_size",
            "n_seekers",
            "n_hiders",
            "prep_steps",
            "n_boxes",
            "n_long_boxes",
        ):
            if getattr(cfg, field) != getattr(geometry, field):
                raise ValueError(f"Incompatible episode {field}")
        if cfg.n_long_boxes and cfg.long_box_length != geometry.long_box_length:
            raise ValueError("Incompatible long box length")
    weights = None
    if args.weights:
        weights = {}
        for item in args.weights:
            name, value = item.split("=", 1)
            if name not in train:
                raise ValueError(f"Missing source {name}")
            weights[tags[name]] = float(value)
    sampler = ChunkSampler(
        PrepEpisodes.concatenate(list(train.values())),
        args.horizon,
        weights,
        args.priority_alpha,
        args.priority_eps,
        dedupe_idle=args.dedupe_idle,
    )
    validation = {}
    for name, episodes in val.items():
        validation[f"{name}/all"] = ChunkSampler(episodes, args.horizon)
        if chunk_change(episodes, args.horizon).any():
            validation[f"{name}/changed"] = ChunkSampler(episodes, args.horizon, changed_only=True)
        else:
            print(f"{name} has no changed validation windows")
    return sampler, validation


def log(writer, step, prefix, metrics):
    values = {key: float(value) for key, value in metrics.items()}
    for key, value in values.items():
        writer.add_scalar(f"{prefix}/{key}", value, step)
    print(step, prefix, " ".join(f"{key}={value:.4f}" for key, value in values.items()), flush=True)


@torch.no_grad()
def evaluate(model, validation, args, writer, step):
    model.eval()
    for name, sampler in validation.items():
        batch = sampler.sample(args.batch, args.device)
        metrics = model.loss(*batch, beta=args.beta)
        for mode in ("posterior_mean", "prior_mean", "zero"):
            metrics[mode] = model.accuracy(*batch, mode)
        if model.latent == "fsq":
            metrics.update(model.code_usage(*batch))
        log(writer, step, f"val/{name}", metrics)
    model.train()


def main():
    args = parse_args()
    torch.manual_seed(0)
    cfg, policies = evaluation.load_run(args.run, device=args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.init:
        model = SkillVAE.load(args.init, args.device)
        args.horizon = model.horizon
    else:
        model = SkillVAE(
            len(BOARD_CHANNELS),
            len(BOARD_VECTOR),
            cfg.n_actions,
            args.horizon,
            args.z_dim,
            args.hidden,
            args.latent,
            args.fsq_levels,
        ).to(args.device)
    train, validation = datasets(args, cfg, policies["hider"][args.run.name])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    with SummaryWriter(str(args.out)) as writer:
        for step in range(1, args.steps + 1):
            batch = train.sample(args.batch, args.device)
            metrics = model.loss(*batch, beta=args.beta)
            optimizer.zero_grad(set_to_none=True)
            metrics["loss"].backward()
            optimizer.step()
            if step % args.eval_every == 0 or step == args.steps:
                log(writer, step, "train", {k: v.detach() for k, v in metrics.items()})
                evaluate(model, validation, args, writer, step)
                model.save(args.out / "skill_vae.pt")
                writer.flush()


if __name__ == "__main__":
    main()
