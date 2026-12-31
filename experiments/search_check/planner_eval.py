"""プランナーを隠れる側として評価する（評価用の地図、鬼は 2.5 億の方策で固定）。

候補の作り方ごとに（branch_check.py の出力。行動列つき）:
  1. 地図ごとに、準備の終わりの状態が同じ候補を1つにまとめる。
  2. 得点で順に絞って1本選ぶ: 全候補を1回 → 上位16に+4回 → 上位4に+16回（pipeline.select と同じ）。
     準備のあとは、隠れる側も 2.5 億の方策で動く。
  3. 選んだ手順を新しい乱数で21回遊び直し、選ぶときの上振れを除いた得点を測る。
比べる相手（base）は、準備から方策だけで遊んだ得点（同じ開始状態、21回）。

使い方: python planner_eval.py OUT NAME=DIR [NAME=DIR ...] [--maps 256] [--device cpu]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as pl  # noqa: E402
from search_check import FIELDS  # noqa: E402

RUN = "output/aiexp_team/rooms14_box6_prep32_big_g998_view10c135_2v2_seed0_250M"
REPS = 21


def load_dir(d, n_maps):
    """branch_check の出力から、最初の n_maps 地図の開始状態と候補を集める。"""
    starts, acts, cmap, closed, sheltered = [], [], [], [], []
    m0 = 0
    for f in sorted(Path(d).glob("chunk*.npz")):
        if m0 >= n_maps:
            break
        z = np.load(f)
        nm = len(z["start_t"])
        k = len(z["actions"]) // nm
        final = np.concatenate([z["final_pos"].reshape(nm * k, -1),
                                z["final_box_pos"].reshape(nm * k, -1),
                                z["final_box_locked"].astype(np.int8)], axis=1)
        for m in range(nm):
            rows = np.arange(m * k, (m + 1) * k)
            _, first = np.unique(final[rows], axis=0, return_index=True)
            rows = rows[np.sort(first)]
            acts.append(z["actions"][rows])
            cmap.append(np.full(len(rows), m0 + m))
            closed.append(z["closed"][rows])
            sheltered.append(z["sheltered"][rows])
        starts.append({f_: z[f"start_{f_}"] for f_ in FIELDS})
        m0 += nm
    starts = {f_: np.concatenate([s[f_] for s in starts])[:n_maps] for f_ in FIELDS}
    cmap = np.concatenate(cmap)
    keep = cmap < n_maps
    return (starts, np.concatenate(acts)[keep].astype(np.int64), cmap[keep],
            np.concatenate(closed)[keep], np.concatenate(sheltered)[keep])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("dirs", nargs="+")
    p.add_argument("--maps", type=int, default=256)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--run", default=RUN)
    p.add_argument("--seeker", help="鬼の方策を差し替える（seeker_ppo.py の seeker_*.pt）")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, seeker, hider = pl.load(args.run, args.device)
    if args.seeker:
        seeker.load_state_dict(torch.load(args.seeker, map_location=args.device))
        seeker.eval()
    pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED)
    play = lambda starts, rows, acts, seed: pl.play_many(  # noqa: E731
        cfg, pool, seeker, hider, starts, rows, acts, seed, args.device, args.batch)
    lines = []
    base = None
    for item in args.dirs:
        name, d = item.split("=", 1)
        t0 = time.time()
        starts, acts, cmap, closed, sheltered = load_dir(d, args.maps)
        if base is None:
            ref = starts
            rows = np.repeat(np.arange(args.maps), REPS)
            base = play(starts, rows, None, 5).reshape(args.maps, REPS).mean(1)
        for f_ in FIELDS:  # 開始状態が方法によらず同じことを確かめる
            assert (starts[f_] == ref[f_]).all(), (name, f_)
        n = len(acts)
        scores, counts = np.zeros(n), np.zeros(n, dtype=int)
        rng = np.random.default_rng(0)

        def add(idx, reps, tag):
            r = np.repeat(idx, reps)
            s = play(starts, cmap[r], acts[r], tag)
            np.add.at(scores, r, s)
            np.add.at(counts, r, 1)

        def top(idx_all, values, size):
            keep = []
            for m in range(args.maps):
                idx = idx_all[cmap[idx_all] == m]
                order = np.lexsort((rng.random(len(idx)), -values[idx]))
                keep.append(idx[order[:size]])
            return np.concatenate(keep)

        add(np.arange(n), 1, 1)
        a_idx = top(np.arange(n), scores.copy(), 16)
        add(a_idx, 4, 2)
        b_idx = top(a_idx, scores / np.maximum(counts, 1), 4)
        add(b_idx, 16, 3)
        pick = top(b_idx, scores / np.maximum(counts, 1), 1)
        sel = (scores / np.maximum(counts, 1))[pick]
        fresh = play(starts, np.repeat(cmap[pick], REPS), np.repeat(acts[pick], REPS, 0), 7)
        fresh = fresh.reshape(-1, REPS).mean(1)
        np.savez(out / f"{name}.npz", pick=pick, sel=sel, fresh=fresh, base=base,
                 closed=closed[pick], sheltered=sheltered[pick], cmap=cmap[pick])
        diff = fresh - base
        chase = cfg.max_steps - cfg.prep_steps
        seen = lambda s: (chase - s) / (2 * chase) * 100  # noqa: E731
        line = (f"{name:<16} 候補 {n / args.maps:5.1f}/地図 | 選んだときの得点 {sel.mean():+6.1f} | "
                f"遊び直し {fresh.mean():+6.1f}（見られた割合 {seen(fresh.mean()):4.1f}%） | "
                f"方策だけ {base.mean():+6.1f}（{seen(base.mean()):4.1f}%） | "
                f"差 {diff.mean():+5.1f}±{diff.std() / np.sqrt(len(diff)):.1f} "
                f"（上回る地図 {(diff > 0).sum()}/{args.maps}） | "
                f"選んだ手順: 2人とも囲まれた {(closed[pick] == 2).sum()}、"
                f"固定した箱で {(sheltered[pick] == 2).sum()} | {time.time() - t0:.0f}秒")
        print(line, flush=True)
        lines.append(line)
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
