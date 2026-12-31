"""ループの1周分: 枝分かれ探索（branch_check.py --train-maps）の候補をアーカイブに足す。

1. 地図ごとに、最終状態の重複を除き、その地図の候補の中で珍しい箱の配置に着いたものほど
   選ばれやすくして per_map 本を選ぶ（閉じこもりかどうかでは選ばない）。
2. 意味のない行動を消す（prep_tools.prune_batched、並列）。
3. 空白の STAY を前へ詰める（compact.compact_part、並列）。
4. 前のアーカイブとつなげて保存する。

--picks PICKS.npz を渡すと、1 の代わりに score_select.py が得点で選んだ候補を使う。

使い方: python loop_archive.py SEARCH_DIR PREV.npz OUT.npz [--per-map 16] [--workers 12] [--picks PICKS.npz]
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from search_check import FIELDS  # noqa: E402

RUN = "output/aiexp_team/rooms14_box6_prep32_big_g998_view10c135_2v2_seed0_250M"


def env_setup():
    from wam_hide_and_seek.envs import MapPool
    from wam_hide_and_seek.evaluation import load_run

    cfg, _ = load_run(RUN)
    return cfg, MapPool.generate(cfg, 1000, seed=0)


def prune_part(args):
    starts, actions = args
    from prep_tools import prune_batched

    cfg, pool = env_setup()
    return prune_batched(cfg, pool, starts, actions)[0]


def compact_part(ep):
    from compact import compact_batched

    return compact_batched(ep)[0]


def select(search, per_map, rng, picks=None):
    starts, actions, closed, sheltered = [], [], [], []
    for ci, f in enumerate(sorted(Path(search).glob("chunk*.npz"))):
        d = np.load(f)
        k = len(d["actions"]) // len(d["start_t"])
        final = np.concatenate(
            [
                d["final_pos"].reshape(len(d["actions"]), -1),
                d["final_box_pos"].reshape(len(d["actions"]), -1),
                d["final_box_locked"].astype(np.int8),
            ],
            axis=1,
        )
        for m in range(len(d["start_t"])):
            rows = np.arange(m * k, (m + 1) * k)
            _, first = np.unique(final[rows], axis=0, return_index=True)
            rows = rows[np.sort(first)]  # 最終状態の重複を除く
            _, inv, counts = np.unique(d["box_key"][rows], return_inverse=True, return_counts=True)
            w = 1.0 / counts[inv]  # 珍しい箱の配置ほど選ばれやすく
            pick = rng.choice(rows, size=min(per_map, len(rows)), replace=False, p=w / w.sum())
            if picks is not None:  # 得点で選んだもの（score_select.py）に置き換える
                pick = picks["row"][(picks["chunk"] == ci) & (picks["row"] // k == m)]
                if len(pick) == 0:
                    continue
            starts.append({n: np.repeat(d[f"start_{n}"][m : m + 1], len(pick), 0) for n in FIELDS})
            actions.append(d["actions"][pick])
            closed.append(d["closed"][pick])
            sheltered.append(d["sheltered"][pick])
    starts = {n: np.concatenate([s[n] for s in starts]) for n in FIELDS}
    return starts, np.concatenate(actions).astype(np.int64), np.concatenate(closed), np.concatenate(
        sheltered
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("search")
    p.add_argument("prev")
    p.add_argument("out")
    p.add_argument("--per-map", type=int, default=16)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--picks")
    args = p.parse_args()
    from wam_hide_and_seek.skills import PrepEpisodes, episodes_from_actions

    t0 = time.time()
    starts, actions, closed, sheltered = select(args.search, args.per_map, np.random.default_rng(0),
                                               np.load(args.picks) if args.picks else None)
    n = len(actions)
    print(f"選んだ候補 {n} 本（閉じこもり {(closed == 2).sum()} 本、"
          f"固定した箱で {(sheltered == 2).sum()} 本）", flush=True)
    parts = np.array_split(np.arange(n), args.workers)
    with ProcessPoolExecutor(args.workers) as ex:
        pruned = list(ex.map(prune_part, [({f: v[i] for f, v in starts.items()}, actions[i])
                                           for i in parts]))
    pruned = np.concatenate(pruned)
    print(f"消す: STAY 以外 {(actions != 0).sum()} → {(pruned != 0).sum()}"
          f"（{time.time() - t0:.0f}秒）", flush=True)
    cfg, pool = env_setup()
    eps = episodes_from_actions(cfg, pool, starts, pruned, source_tag=2)
    data = []
    for i in parts:
        d = {k: v[i] for k, v in eps.arrays().items()}
        d["n_seekers"] = eps.n_seekers
        data.append(d)
    with ProcessPoolExecutor(args.workers) as ex:
        compacted = np.concatenate(list(ex.map(compact_part, data)))
    new = episodes_from_actions(cfg, pool, starts, compacted, source_tag=2)
    for k in ("pos", "facing", "box_pos", "box_locked", "held"):
        assert (getattr(new, k)[:, -1] == getattr(eps, k)[:, -1]).all(), k
    print(f"詰める: 完了（{time.time() - t0:.0f}秒）", flush=True)
    prev = PrepEpisodes.load(args.prev)
    prev.source[:] = 2
    out = PrepEpisodes.concatenate([prev, new])
    out.save(args.out)
    print(f"保存: {args.out}（前 {len(prev.source)} 本 + 新しく {n} 本）")


if __name__ == "__main__":
    main()
