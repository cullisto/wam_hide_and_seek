"""1,024本から選んだ「固定した箱での閉じこもり」を本物のルールで再生し、使った箱の数を数える（CPU）。"""
import sys, dataclasses
from pathlib import Path
import numpy as np
argv, sys.argv = sys.argv, ["x"]
import pipeline as pl, planner_wm as pw
cfg, *_ = pl.load(pw.RUN, "cpu"); pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED); st = pw.load_dir("output/search_check/branch/loop8s", 256)[0]
for name in ("pre", "x4"):
    P = [np.load(f) for f in sorted(Path(argv[1], name).glob("part*.npz"))]; cat = lambda k: np.concatenate([p[k] for p in P])  # noqa: E731,B023
    p, acts, shel = cat("pick1024"), cat("acts1024"), cat("shel"); rows = np.flatnonzero(shel[np.arange(256), p] == 2); n = len(rows)
    env = pl.env_from(cfg, pool, pl.take(st, rows), 0); env._observe = lambda: ({}, np.zeros((n, env.n_agents, env.n_agents), dtype=bool))  # noqa: B023
    start, lock0 = np.array(env.state.box_pos), np.array(env.state.box_locked)
    for t in range(32):
        a = np.zeros((n, env.n_agents), dtype=np.int64); a[:, cfg.n_seekers:] = acts[rows, t]; env.step(a)
    ok = pw.cut_off(env, only_locked=True); lock = np.array(env.state.box_locked); moved = (np.array(env.state.box_pos) != start).any(-1)
    need = np.zeros((n, lock.shape[1]), dtype=bool)
    for b in range(lock.shape[1]):  # その箱の固定だけを外すと、閉じこもりが破れるか
        env.state.box_locked[:, b] = False; need[:, b] = lock[:, b] & (pw.cut_off(env, only_locked=True) < 2); env.state.box_locked[:, b] = lock[:, b]
    d = np.abs(np.diff(np.array(env.state.pos)[:, cfg.n_seekers:], axis=1)).sum((1, 2))
    print(f"{name}: {n}地図 再生しても閉じこもり {(ok == 2).sum()} 始まりで固定済み {lock0.sum()} | 欠かせない箱の数ごとの地図 {np.bincount(need.sum(1)).tolist()} うち動かした箱 {np.bincount((need & moved).sum(1)).tolist()} | 固定した箱の平均 {lock.sum(1).mean():.1f} 2人の距離の中央値 {np.median(d):.0f}")
    print("   地図 欠かせない箱/動かした箱:", " ".join(f"{r}:{x}/{y}" for r, x, y in zip(rows, need.sum(1), (need & moved).sum(1))))
