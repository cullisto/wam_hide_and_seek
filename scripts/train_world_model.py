"""Record games of a trained run and train the world model on them.

Usage:
    uv run python scripts/train_world_model.py output/team_250M --run-name world_model

Writes output/<run-name>/world_model.pt and report.json, which holds the accuracy on games
that were not used for training. ``real_steps`` in it counts the recorded steps.
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from wam_hide_and_seek.envs import MapPool, VecHideAndSeek
from wam_hide_and_seek.evaluation import EVAL_MAP_SEED, load_run
from wam_hide_and_seek.ppo import save_checkpoint
from wam_hide_and_seek.world_model import WorldModel, record_games
from wam_hide_and_seek.world_model.accuracy import (
    compare_returns,
    one_step_errors,
    open_loop_accuracy,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="directory written by train_ppo.py")
    parser.add_argument("--run-name", default="world_model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--recordings", type=int, default=20, help="batches of episodes to record")
    parser.add_argument("--updates", type=int, default=30_000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--eval-envs", type=int, default=1024)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--view-hidden", type=int, default=1024)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = args.device
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env_cfg, policies = load_run(args.run, device=device)
    seeker, hider = (next(iter(policies[role].values())) for role in ("seeker", "hider"))
    model = WorldModel(env_cfg, args.channels, args.blocks, args.view_hidden).to(device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)

    pool = MapPool.generate(env_cfg, 1000, seed=args.seed)
    env = VecHideAndSeek(env_cfg, args.num_envs, map_pool=pool, seed=args.seed)
    began = time.perf_counter()
    recordings = [record_games(env, seeker, hider, rng, device) for _ in range(args.recordings)]
    real_steps = sum(len(r) for r in recordings)
    print(
        f"recorded {real_steps / 1e6:.2f}M steps in {time.perf_counter() - began:.0f} s", flush=True
    )
    test_pool = MapPool.generate(env_cfg, 300, seed=EVAL_MAP_SEED)
    test_env = VecHideAndSeek(env_cfg, args.eval_envs, map_pool=test_pool, seed=args.seed)
    test = record_games(test_env, seeker, hider, rng, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.learning_rate, total_steps=args.updates, pct_start=0.05
    )
    began = time.perf_counter()
    for update in range(1, args.updates + 1):
        recording = recordings[rng.integers(len(recordings))]
        idx = torch.randint(len(recording), (args.batch_size,), device=device)
        loss, _ = model.loss(*recording.take(idx))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if update % max(1, args.updates // 20) == 0:
            errors = one_step_errors(model, test)
            shown = ", ".join(f"{name} {value:.2%}" for name, value in errors.items())
            seconds = time.perf_counter() - began
            print(f"{update} ({seconds:.0f} s) loss {loss.item():.4f}, wrong: {shown}", flush=True)

    report = {
        "real_steps": real_steps,
        "one_step_errors": one_step_errors(model, test),
        "open_loop": open_loop_accuracy(model, test),
        "hider_return": compare_returns(model, test_env, seeker, hider, device),
    }
    for row in report["open_loop"]:
        print("  ".join(f"{k} {v:.3f}" if k != "step" else f"step {v:>2}" for k, v in row.items()))
    print("hider return:", {k: round(v, 2) for k, v in report["hider_return"].items()})
    out = Path("output") / args.run_name
    state = {
        "model": model.state_dict(),
        "sizes": model.sizes,
        "env_cfg": dataclasses.asdict(env_cfg),
        "real_steps": real_steps,
    }
    save_checkpoint(out / "world_model.pt", state)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
