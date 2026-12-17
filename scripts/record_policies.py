"""Record how a trained run plays at different stages of its training.

Usage:
    uv run python scripts/record_policies.py output/e1_seed0
    uv run python scripts/record_policies.py output/e1_seed0 --snapshots 3 --episodes 5

Each panel shows the seeker and the hider of one stage playing each other, oldest on the
left. All panels start from the same map and positions. See envs/render.py for the colours.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wam_hide_and_seek.envs import MapPool, save_video
from wam_hide_and_seek.evaluation import EVAL_MAP_SEED, load_run, record_episode

GAP = 12
LABEL_HEIGHT = 28


def label(text: str, width: int) -> np.ndarray:
    image = Image.new("RGB", (width, LABEL_HEIGHT), "white")
    font = ImageFont.load_default(size=18)
    ImageDraw.Draw(image).text((2, 3), text, fill="black", font=font)
    return np.asarray(image)


def side_by_side(panels: list[np.ndarray]) -> np.ndarray:
    gap = np.full((panels[0].shape[0], GAP, 3), 255, dtype=np.uint8)
    row = [part for panel in panels for part in (panel, gap)]
    return np.concatenate(row[:-1], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="directory written by train_ppo.py")
    parser.add_argument("--snapshots", type=int, default=3, help="past policies shown")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--out", type=Path, help="default: <run>/stages.mp4")
    args = parser.parse_args()
    if not (args.run / "checkpoint.pt").exists():
        parser.error(f"{args.run} has no checkpoint.pt")
    if args.episodes < 1 or args.snapshots < 0:
        parser.error("--episodes must be >= 1 and --snapshots >= 0")

    cfg, policies = load_run(args.run, args.snapshots)
    map_pool = MapPool.generate(cfg, 300, seed=EVAL_MAP_SEED)
    # Both roles take their snapshots at the same iterations, so the names match.
    stages = list(policies["seeker"])

    frames = []
    for seed in range(args.seed, args.seed + args.episodes):
        panels, results = [], []
        for stage in stages:
            seeker, hider = policies["seeker"][stage], policies["hider"][stage]
            episode, seeker_return = record_episode(seeker, hider, cfg, map_pool, seed)
            header = label(stage.partition("@")[2] or "final", episode[0].shape[1])
            panels.append([np.concatenate([header, frame]) for frame in episode])
            results.append(f"{stage} {seeker_return:+.0f}")
        rows = [side_by_side(list(step)) for step in zip(*panels, strict=True)]
        frames += rows + [rows[-1]] * args.fps  # one second between episodes
        print(f"seed {seed}: seeker return " + ", ".join(results))

    path = save_video(args.out or args.run / "stages.mp4", frames, fps=args.fps)
    print(f"saved {len(frames)} frames to {path}")


if __name__ == "__main__":
    main()
