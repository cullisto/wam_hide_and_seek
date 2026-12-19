"""Play hide-and-seek with random agents and save a video, to check the rules by eye.

Usage:
    uv run python scripts/random_rollout.py
    uv run python scripts/random_rollout.py --episodes 5 --view-angle 120 --out output/cone.gif
    uv run python scripts/random_rollout.py --n-boxes 2 --out output/boxes.mp4
    uv run python scripts/random_rollout.py --n-boxes 6 --n-rooms 1 4 --out output/rooms.mp4
"""

import argparse
from pathlib import Path

import numpy as np

from wam_hide_and_seek.envs import EnvConfig, HideAndSeekParallelEnv, save_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("output/random_rollout.mp4"))
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-seekers", type=int, default=1)
    parser.add_argument("--n-hiders", type=int, default=1)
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
    parser.add_argument("--view-angle", type=float, default=360.0)
    parser.add_argument(
        "--sticky",
        type=float,
        default=0.7,
        help="probability of repeating the previous action, so agents cover more ground",
    )
    args = parser.parse_args()

    cfg = EnvConfig(
        n_seekers=args.n_seekers,
        n_hiders=args.n_hiders,
        team_start_distance=args.team_start_distance,
        n_boxes=args.n_boxes,
        n_long_boxes=args.n_long_boxes,
        long_box_length=args.long_box_length,
        view_angle=args.view_angle,
        n_rooms=tuple(args.n_rooms) if args.n_rooms else None,
        prep_steps=args.prep_steps,
        view_radius=args.view_radius,
    )
    env = HideAndSeekParallelEnv(cfg, render_mode="rgb_array")
    rng = np.random.default_rng(args.seed)

    frames = []
    for episode in range(args.episodes):
        env.reset(seed=args.seed + episode)
        frames.append(env.render())
        actions = {a: int(rng.integers(cfg.n_actions)) for a in env.agents}
        returns = dict.fromkeys(env.possible_agents, 0.0)
        while env.agents:
            for a in env.agents:
                if rng.random() >= args.sticky:
                    actions[a] = int(rng.integers(cfg.n_actions))
            _, rewards, _, _, _ = env.step(actions)
            for a, r in rewards.items():
                returns[a] += r
            frames.append(env.render())
        frames += [frames[-1]] * (args.fps // 2)  # short pause between episodes
        print(f"episode {episode}: " + ", ".join(f"{a} {r:+.0f}" for a, r in returns.items()))

    path = save_video(args.out, frames, fps=args.fps)
    print(f"saved {len(frames)} frames to {path}")


if __name__ == "__main__":
    main()
