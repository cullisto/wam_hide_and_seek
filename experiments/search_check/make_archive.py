"""探索の候補（pipe_big/search）から、VAE の学習用のアーカイブ（PrepEpisodes の npz）を作る。

地図ごとに、最終状態の重複を除いた候補から一様に per_map 本を選ぶ。閉じこもりかどうかでは選ばない。
--prune で、結果を変えない行動を STAY に置き換える（prep_tools.prune）。

使い方: python make_archive.py SEARCH_DIR OUT.npz [--per-map 32] [--maps 1024] [--prune]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from search_check import FIELDS  # noqa: E402

from wam_hide_and_seek.envs import MapPool  # noqa: E402
from wam_hide_and_seek.evaluation import load_run  # noqa: E402
from wam_hide_and_seek.skills import PrepEpisodes, episodes_from_actions  # noqa: E402

RUN = "output/aiexp_team/rooms14_box6_prep32_big_g998_view10c135_2v2_seed0_250M"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("search", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--per-map", type=int, default=32)
    p.add_argument("--maps", type=int, default=1024)
    p.add_argument("--prune", action="store_true")
    p.add_argument("--run", default=RUN)
    p.add_argument("--shard", default="0/1", help="i/n: 地図を n 個に分けた i 番目だけを作る")
    args = p.parse_args()
    cfg, _ = load_run(args.run)
    pool = MapPool.generate(cfg, 1000, seed=0)
    rng = np.random.default_rng(0)
    starts, actions, closed, sheltered = [], [], [], []
    shard, n_shards = map(int, args.shard.split("/"))
    seen = 0
    for f in sorted(args.search.glob("chunk*.npz")):
        d = np.load(f)
        n_maps = len(d["start_t"])
        for m in range(n_maps):
            seen += 1
            if seen > args.maps:
                break
            if (seen - 1) % n_shards != shard:
                continue
            idx = np.flatnonzero(d["cand_map"] == m)
            pick = rng.choice(idx, size=min(args.per_map, len(idx)), replace=False)
            starts.append({n: np.repeat(d[f"start_{n}"][m : m + 1], len(pick), 0) for n in FIELDS})
            actions.append(d["actions"][pick])
            closed.append(d["closed"][pick])
            sheltered.append(d["sheltered"][pick])
    starts = {n: np.concatenate([s[n] for s in starts]) for n in FIELDS}
    actions = np.concatenate(actions).astype(np.int64)
    closed, sheltered = np.concatenate(closed), np.concatenate(sheltered)
    print(f"{len(actions)} 本、閉じこもり {(closed == 2).sum()} 本、"
          f"固定した箱で閉じこもり {(sheltered == 2).sum()} 本", flush=True)
    if args.prune:
        from prep_tools import prune

        t0 = time.time()
        before = (actions != 0).sum()
        actions, _ = prune(cfg, pool, starts, actions)
        print(f"削除: STAY 以外の行動 {before} → {(actions != 0).sum()}（{time.time() - t0:.0f}秒）")
    episodes = episodes_from_actions(cfg, pool, starts, actions.astype(np.int64), source_tag=2)
    episodes.save(args.out)
    print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
