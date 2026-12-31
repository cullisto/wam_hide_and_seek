"""ループのアーカイブに入れる候補を、鬼と遊ばせた得点で選ぶ（箱の配置の珍しさは使わない）。

枝分かれ探索（branch_check.py --train-maps）の出力から、地図ごとに次のように選ぶ。
  1. 準備の終わりの状態が同じ候補を1つにまとめる。
  2. 多様性のための区分: 隠れる側2人の位置を 4x4 マスに粗くした組（箱の配置は使わない）。
     区分ごとに1本ずつ無作為に取り、足りなければ残りから無作為に足して、n_cands 本を候補にする。
  3. 全候補を1回遊ぶ → 地図ごとの上位 n_top に +extra 回（準備のあとは 2.5 億の方策どうし）。
  4. 平均の得点の高い順に、まず区分が重ならないように per_map 本を取り、足りなければ残りの上位で埋める。
比べるために、loop_archive.py の今の選び方（箱の配置の珍しさ）で選んだものと、多様性の指標を並べて出す。

使い方: python score_select.py SEARCH_DIR OUT.npz [--maps 1024] [--device cuda] [--compare-plays 0]
出力: chunk（ファイルの番号）、row（ファイルの中の行）、map（通しの地図番号）、score、plays、bucket。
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


def load(search, n_maps):
    """地図ごとに、重複を除いた候補の (chunk, row) と、開始状態をまとめる。"""
    maps, starts = [], []
    for ci, f in enumerate(sorted(Path(search).glob("chunk*.npz"))):
        if len(maps) >= n_maps:
            break
        z = np.load(f)
        nm = len(z["start_t"])
        k = len(z["actions"]) // nm
        final = np.concatenate([z["final_pos"].reshape(nm * k, -1),
                                z["final_box_pos"].reshape(nm * k, -1),
                                z["final_box_locked"].astype(np.int8)], axis=1)
        h = z["final_pos"][:, 2:].astype(np.int64) // 4  # 隠れる側（鬼が先に並ぶ）
        cell = np.sort(h[..., 0] * 4 + h[..., 1], axis=1)
        bucket = cell[:, 0] * 16 + cell[:, 1]
        moved = (z["final_box_pos"] != np.repeat(z["start_box_pos"], k, 0)).any(-1).sum(-1)
        for m in range(nm):
            rows = np.arange(m * k, (m + 1) * k)
            _, first = np.unique(final[rows], axis=0, return_index=True)
            rows = rows[np.sort(first)]
            maps.append({
                "chunk": ci, "rows": rows, "bucket": bucket[rows], "box_key": z["box_key"][rows],
                "closed": z["closed"][rows], "sheltered": z["sheltered"][rows],
                "moved": moved[rows], "locked": z["final_box_locked"][rows].sum(-1),
                "actions": z["actions"][rows].astype(np.int64),
            })
        starts.append({f_: z[f"start_{f_}"] for f_ in FIELDS})
    starts = {f_: np.concatenate([s[f_] for s in starts])[:n_maps] for f_ in FIELDS}
    return maps[:n_maps], starts


def novelty_pick(m, per_map, rng):
    """loop_archive.select と同じ選び方（箱の配置の珍しさで重み付け）。"""
    _, inv, counts = np.unique(m["box_key"], return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv]
    return rng.choice(len(m["rows"]), size=min(per_map, len(m["rows"])), replace=False,
                      p=w / w.sum())


def diverse_cands(m, n_cands, rng):
    """区分ごとに1本ずつ、足りなければ残りから無作為に。"""
    order = rng.permutation(len(m["rows"]))
    _, first = np.unique(m["bucket"][order], return_index=True)
    one = order[np.sort(first)]
    one = one[rng.permutation(len(one))][:n_cands]
    rest = np.setdiff1d(order, one)
    rest = rest[rng.permutation(len(rest))][: n_cands - len(one)]
    return np.concatenate([one, rest])


def diverse_top(idx, mean, bucket, per_map):
    """得点の高い順に、まず区分が重ならないように取り、足りなければ残りの上位で埋める。"""
    order = idx[np.argsort(-mean[idx], kind="stable")]
    _, first = np.unique(bucket[order], return_index=True)
    head = order[np.sort(first)][:per_map]
    rest = np.array([i for i in order if i not in set(head)], dtype=int)
    return np.concatenate([head, rest[: per_map - len(head)]])


def stats(maps, picks, label, score=None):
    get = lambda key: np.concatenate([m[key][p] for m, p in zip(maps, picks, strict=True)])  # noqa: E731
    per = lambda key: np.mean([len(np.unique(m[key][p])) for m, p in zip(maps, picks, strict=True)])  # noqa: E731
    acts = get("actions")
    line = (f"{label:<10} {sum(len(p) for p in picks):6d}本 | 地図ごとの違う区分 {per('bucket'):5.2f}"
            f" 違う箱の配置 {per('box_key'):5.2f} | 動いた箱 {get('moved').mean():.2f}"
            f" 固定 {get('locked').mean():.2f} | STAY 以外 {(acts != 0).sum((1, 2)).mean():.1f}"
            f" | 2人とも囲まれた {(get('closed') == 2).sum()} 固定した箱で {(get('sheltered') == 2).sum()}")
    if score is not None:
        line += f" | 得点 {score:+.1f}"
    print(line, flush=True)
    return line


def main():
    p = argparse.ArgumentParser()
    p.add_argument("search")
    p.add_argument("out")
    p.add_argument("--maps", type=int, default=1024)
    p.add_argument("--per-map", type=int, default=16)
    p.add_argument("--n-cands", type=int, default=48)
    p.add_argument("--n-top", type=int, default=24)
    p.add_argument("--extra", type=int, default=3)
    p.add_argument("--compare-plays", type=int, default=0,
                   help="珍しさで選んだものも、この回数ずつ遊んで得点を比べる（0 なら遊ばない）")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--run", default=RUN)
    p.add_argument("--seeker", help="鬼の方策を差し替える（seeker_ppo.py の seeker_*.pt）")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    cfg, seeker, hider = pl.load(args.run, args.device)
    if args.seeker:
        seeker.load_state_dict(torch.load(args.seeker, map_location=args.device))
        seeker.eval()
    pool = pl.MapPool.generate(cfg, 1000, seed=0)  # 学習用の地図（branch_check --train-maps と同じ）
    maps, starts = load(args.search, args.maps)
    rng = np.random.default_rng(0)

    cand = [diverse_cands(m, args.n_cands, rng) for m in maps]
    mi = np.concatenate([np.full(len(c), i) for i, c in enumerate(cand)])
    ci = np.concatenate(cand)
    acts = np.concatenate([m["actions"][c] for m, c in zip(maps, cand, strict=True)])
    n = len(ci)
    total, plays = np.zeros(n), np.zeros(n, dtype=int)

    def add(idx, reps, seed):
        r = np.repeat(idx, reps)
        s = pl.play_many(cfg, pool, seeker, hider, starts, mi[r], acts[r], seed, args.device, args.batch)
        np.add.at(total, r, s)
        np.add.at(plays, r, 1)

    add(np.arange(n), 1, 11)
    print(f"1回目: {n} 本（{time.time() - t0:.0f}秒）", flush=True)
    top = np.concatenate([np.flatnonzero(mi == i)[np.argsort(-total[mi == i], kind="stable")][: args.n_top]
                          for i in range(len(maps))])
    add(top, args.extra, 12)
    print(f"上位に +{args.extra} 回: {len(top)} 本（{time.time() - t0:.0f}秒）", flush=True)
    mean = total / np.maximum(plays, 1)
    bucket = np.concatenate([m["bucket"][c] for m, c in zip(maps, cand, strict=True)])
    chosen = [diverse_top(top[mi[top] == i], mean, bucket, args.per_map) for i in range(len(maps))]
    picks = [ci[c] for c in chosen]

    lines = []
    nov = [novelty_pick(m, args.per_map, np.random.default_rng(i)) for i, m in enumerate(maps)]
    nov_score = None
    if args.compare_plays:
        nm_ = np.concatenate([np.full(len(q), i) for i, q in enumerate(nov)])
        na = np.concatenate([m["actions"][q] for m, q in zip(maps, nov, strict=True)])
        r = np.repeat(np.arange(len(nm_)), args.compare_plays)
        nov_score = pl.play_many(cfg, pool, seeker, hider, starts, nm_[r], na[r], 13,
                                 args.device, args.batch).mean()
    lines.append(stats(maps, nov, "珍しさ", nov_score))
    sel = np.concatenate(chosen)
    lines.append(stats(maps, picks, "得点", mean[sel].mean()))
    rnd = [np.random.default_rng(1000 + i).choice(len(m["rows"]), min(args.per_map, len(m["rows"])),
                                                    replace=False) for i, m in enumerate(maps)]
    lines.append(stats(maps, rnd, "無作為"))
    lines.append(f"（得点は選ぶときの平均で上振れを含む。{time.time() - t0:.0f}秒）")
    print(lines[-1])
    Path(args.out).with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez(args.out,
             chunk=np.concatenate([np.full(len(q), m["chunk"]) for m, q in zip(maps, picks, strict=True)]),
             row=np.concatenate([m["rows"][q] for m, q in zip(maps, picks, strict=True)]),
             map=np.concatenate([np.full(len(q), i) for i, q in enumerate(picks)]),
             score=mean[sel], plays=plays[sel],
             bucket=np.concatenate([m["bucket"][q] for m, q in zip(maps, picks, strict=True)]))


if __name__ == "__main__":
    main()
