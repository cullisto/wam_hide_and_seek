"""Play trained policies against each other and a random one, on maps unseen in training.

Usage:
    uv run python scripts/evaluate.py output/e1_seed0
    uv run python scripts/evaluate.py output/e1_seed0 output/e1_seed1 --snapshots 3

Every seeker meets every hider. ``random`` acts at random, and ``<run>@1`` is the oldest
past policy chosen with --snapshots.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from torch import nn

from wam_hide_and_seek.envs import N_ACTIONS, EnvConfig, MapPool, VecHideAndSeek
from wam_hide_and_seek.evaluation import EVAL_MAP_SEED, RandomPolicy, play_match
from wam_hide_and_seek.ppo import ActorCritic, load_checkpoint

ROLES = ("seeker", "hider")


def load_run(
    run_dir: Path, snapshots: int, device: str
) -> tuple[EnvConfig, dict[str, dict[str, nn.Module]]]:
    """Read a run's environment settings and its policies: ``{role: {name: policy}}``."""
    ckpt = load_checkpoint(run_dir / "checkpoint.pt", device)
    env_cfg = EnvConfig(**ckpt["env_cfg"])
    env = VecHideAndSeek(env_cfg, 1, map_pool=MapPool.generate(env_cfg, 1, seed=0))

    def build(state_dict: dict) -> nn.Module:
        policy = ActorCritic(env.grid_shape, env.vector_size, N_ACTIONS, ckpt["cfg"]["hidden_size"])
        policy.load_state_dict(state_dict)
        return policy.to(device)

    policies = {}
    for role in ROLES:
        pool = ckpt["pools"][role]
        # Evenly spaced from the oldest to the newest.
        picked = np.unique(np.linspace(0, len(pool) - 1, min(snapshots, len(pool))).astype(int))
        policies[role] = {f"{run_dir.name}@{k}": build(pool[i]) for k, i in enumerate(picked, 1)}
        policies[role][run_dir.name] = build(ckpt["policies"][role])
    return env_cfg, policies


def print_table(title: str, rows: list[str], columns: list[str], cells: list[list[str]]) -> None:
    first = max(len(name) for name in [*rows, "seeker \\ hider"])
    widths = [max(len(c), *(len(row[j]) for row in cells)) for j, c in enumerate(columns)]
    print(f"\n{title}")
    for name, row in [("seeker \\ hider", columns), *zip(rows, cells, strict=True)]:
        print(
            "  ".join([name.ljust(first), *(v.rjust(w) for v, w in zip(row, widths, strict=True))])
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+", help="directories written by train_ppo.py")
    parser.add_argument("--episodes", type=int, default=1024, help="episodes per match")
    parser.add_argument("--n-maps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0, help="start positions and actions")
    parser.add_argument("--snapshots", type=int, default=0, help="past policies used per run")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--csv", type=Path, help="also write the results to this file")
    args = parser.parse_args()
    if args.episodes < 1 or args.snapshots < 0:
        parser.error("--episodes must be >= 1 and --snapshots >= 0")
    if len({run.name for run in args.runs}) < len(args.runs):
        parser.error("the run directories must have different names")

    policies: dict[str, dict[str, nn.Module]] = {role: {"random": RandomPolicy()} for role in ROLES}
    env_cfg = None
    for run in args.runs:
        if not (run / "checkpoint.pt").exists():
            parser.error(f"{run} has no checkpoint.pt")
        run_cfg, loaded = load_run(run, args.snapshots, args.device)
        if env_cfg is not None and run_cfg != env_cfg:
            parser.error(f"{run} was trained with different environment settings")
        env_cfg = run_cfg
        for role in ROLES:
            policies[role].update(loaded[role])

    map_pool = MapPool.generate(env_cfg, args.n_maps, seed=EVAL_MAP_SEED)
    results = {
        (s, h): play_match(seeker, hider, env_cfg, map_pool, args.episodes, args.seed, args.device)
        for s, seeker in policies["seeker"].items()
        for h, hider in policies["hider"].items()
    }

    seekers, hiders = list(policies["seeker"]), list(policies["hider"])
    print(f"{args.episodes} episodes per match, {args.n_maps} maps unseen in training")
    for title, show in (
        ("Seeker win rate", lambda r: f"{r.seeker_win_rate:.1%}"),
        ("Share of the chase in which the hider is seen", lambda r: f"{r.seen_rate:.1%}"),
        (
            "Seeker return (mean +- standard error)",
            lambda r: f"{r.mean_return:+.1f} +- {r.return_stderr:.1f}",
        ),
    ):
        cells = [[show(results[s, h]) for h in hiders] for s in seekers]
        print_table(title, seekers, hiders, cells)

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            columns = ("seeker_win_rate", "seen_rate", "mean_return", "return_stderr")
            writer.writerow(["seeker", "hider", "episodes", *columns])
            for (s, h), r in results.items():
                writer.writerow([s, h, args.episodes, *(getattr(r, c) for c in columns)])
        print(f"\nsaved {args.csv}")


if __name__ == "__main__":
    main()
