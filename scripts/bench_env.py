"""Measure the throughput of the batched hide-and-seek environment with random actions.

Usage:
    uv run python scripts/bench_env.py
    uv run python scripts/bench_env.py --num-envs 1024 4096 --steps 400 --n-seekers 2 --n-hiders 2
"""

import argparse
import time

import numpy as np

from wam_hide_and_seek.envs import EnvConfig, MapPool, VecHideAndSeek


def bench(cfg: EnvConfig, pool: MapPool, num_envs: int, steps: int, seed: int) -> dict:
    env = VecHideAndSeek(cfg, num_envs=num_envs, map_pool=pool, seed=seed)
    env.reset()
    rng = np.random.default_rng(seed)
    actions = rng.integers(0, cfg.n_actions, size=(steps, num_envs, cfg.n_agents))

    env.step(actions[0])  # warm-up
    observe = 0.0
    original = env._observe

    def timed_observe():
        nonlocal observe
        t0 = time.perf_counter()
        out = original()
        observe += time.perf_counter() - t0
        return out

    env._observe = timed_observe
    start = time.perf_counter()
    for a in actions:
        env.step(a)
    total = time.perf_counter() - start
    return {
        "env_steps_per_s": steps * num_envs / total,
        "ms_per_step": total / steps * 1e3,
        "observe_share": observe / total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-envs", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--n-seekers", type=int, default=1)
    parser.add_argument("--n-hiders", type=int, default=1)
    parser.add_argument("--n-boxes", type=int, default=0)
    parser.add_argument(
        "--n-long-boxes", type=int, default=0, help="how many of the boxes are long"
    )
    parser.add_argument("--long-box-length", type=int, default=EnvConfig().long_box_length)
    parser.add_argument("--view-angle", type=float, default=360.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = EnvConfig(
        n_seekers=args.n_seekers,
        n_hiders=args.n_hiders,
        n_boxes=args.n_boxes,
        n_long_boxes=args.n_long_boxes,
        long_box_length=args.long_box_length,
        view_angle=args.view_angle,
    )
    pool = MapPool.generate(cfg, n_maps=1000, seed=args.seed)
    print(
        f"agents: {cfg.n_seekers} vs {cfg.n_hiders}, "
        f"boxes: {cfg.n_boxes} ({cfg.n_long_boxes} long), view_angle={cfg.view_angle}"
    )
    header = ("num_envs", "ms/step", "env-steps/s", "agent-steps/s", "observe")
    print("{:>9} {:>9} {:>13} {:>14} {:>8}".format(*header))
    for n in args.num_envs:
        r = bench(cfg, pool, n, args.steps, args.seed)
        print(
            f"{n:>9} {r['ms_per_step']:>9.2f} {r['env_steps_per_s']:>13,.0f} "
            f"{r['env_steps_per_s'] * cfg.n_agents:>14,.0f} {r['observe_share']:>8.0%}"
        )


if __name__ == "__main__":
    main()
