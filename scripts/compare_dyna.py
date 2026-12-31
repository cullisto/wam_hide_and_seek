"""Compare runs of train_dyna.py by the real steps they needed.

Usage:
    uv run python scripts/compare_dyna.py output/ppo_seed* output/warm_seed* output/mixed_seed*

Runs whose names differ only in ``_seed<number>`` form one condition. Prints the mean return
on the evaluation maps at the same numbers of real steps and saves a plot of all curves.
"""

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ("#4C78A8", "#E45756", "#54A24B", "#B279A2", "#F58518")


def read(run: Path) -> tuple[np.ndarray, np.ndarray]:
    """Real steps and returns of one run, from the end of its warm start on."""
    with (run / "evals.csv").open(encoding="utf-8") as f:
        rows = [(float(r["real_steps"]), float(r["mean_return"])) for r in csv.DictReader(f)]
    begin = max(i for i, (x, _) in enumerate(rows) if x == 0)
    steps, returns = np.array(rows[begin:]).T
    return steps, returns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument(
        "--at", type=float, nargs="+", default=[0, 5e6, 10e6, 20e6, 30e6, 60e6], help="real steps"
    )
    parser.add_argument("--out", type=Path, default=Path("output/dyna_comparison.png"))
    args = parser.parse_args()

    groups: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for run in args.runs:
        groups.setdefault(re.sub(r"_seed\d+$", "", run.name), []).append(read(run))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = max(len(name) for name in groups)
    print(" " * width, *(f"{x / 1e6:>12.0f}M" for x in args.at))
    for color, (name, curves) in zip(COLORS, groups.items(), strict=False):
        for k, (x, y) in enumerate(curves):
            ax.plot(x / 1e6, y, color=color, alpha=0.8, label=name if k == 0 else None)
        cells = []
        for at in args.at:
            # A run stops up to one batch short of its target.
            values = [np.interp(at, x, y) for x, y in curves if x[-1] >= at * 0.97]
            text = f"{np.mean(values):+.1f}" if values else "-"
            if len(values) > 1:
                text += f" ±{np.std(values, ddof=1):.1f}"
            cells.append(f"{text:>13}")
        print(f"{name:{width}}", *cells, f"  ({len(curves)} seeds)")
    print("± is the standard deviation over seeds")
    ax.set_xlabel("real environment steps (millions)")
    ax.set_ylabel("return against the fixed opponent")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
