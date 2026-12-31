"""アーカイブ（PrepEpisodes の npz）の空白の STAY を前へ詰める。

消した行動の跡の STAY は、時刻に意味がない。そこで、隠れる側の行動を前の STAY と入れ替え、
準備の終わりの状態（位置・向き・箱の位置・固定・持っている箱）が変わらなければ採用する。
変わる場合、その STAY は「待つ必要があった」とみなして残す。

1. 両方の隠れる側の行動を一度に前へ詰めて試す（多くの手順はこれで済む）。
2. 残りは、後ろの時刻から順に「行動を1つ前の STAY と入れ替える」を試し、変わらなくなるまで繰り返す。

使い方: python compact.py IN.npz OUT.npz [--workers 12]
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

RUN = "output/aiexp_team/rooms14_box6_prep32_big_g998_view10c135_2v2_seed0_250M"
STAY = 0


def _setup():
    from wam_hide_and_seek.envs import EnvConfig, MapPool
    from wam_hide_and_seek.ppo.checkpoint import load_checkpoint

    cfg = EnvConfig(**load_checkpoint(Path(RUN) / "checkpoint.pt", "cpu")["env_cfg"])
    return cfg, MapPool.generate(cfg, 1, seed=0)


def final_keys(cfg, pool, ep, rows, acts):
    """エピソード ep の行 rows を、隠れる側の行動 acts (n, T, nh) で遊び直した終わりの状態。"""
    from wam_hide_and_seek.envs import VecHideAndSeek

    n = len(rows)
    env = VecHideAndSeek(cfg, n, map_pool=pool, seed=0)
    env.reset()
    s = env.state
    s.map_idx = np.zeros(n, dtype=np.int64)
    s.t = np.zeros(n, dtype=np.int64)
    s.walls = ep["walls"][rows].copy()
    s.pos = ep["pos"][rows, 0].astype(np.int64)
    s.facing = ep["facing"][rows, 0].astype(np.int64)
    s.box_pos = ep["box_pos"][rows, 0].astype(np.int64)
    s.box_shape = ep["box_shape"][rows].astype(np.int64)
    s.box_locked = ep["box_locked"][rows, 0].copy()
    s.held = ep["held"][rows, 0].astype(np.int64)
    a = env.n_agents
    env._observe = lambda: ({}, np.zeros((n, a, a), dtype=bool))
    full = np.zeros((n, a), dtype=np.int64)
    for t in range(acts.shape[1]):
        full[:, ~env.is_seeker] = acts[:, t]
        env.step(full)
    s = env.state
    flat = np.concatenate(
        [s.pos.reshape(n, -1), s.facing, s.box_pos.reshape(n, -1), s.box_locked, s.held], axis=1
    ).astype(np.int16)
    return np.array([r.tobytes() for r in flat], dtype=object)


def compact_part(ep):
    cfg, pool = _setup()
    ns = int(ep["n_seekers"])
    acts = ep["actions"][:, :, ns:].astype(np.int64).copy()
    n, T, nh = acts.shape
    rows = np.arange(n)
    target = final_keys(cfg, pool, ep, rows, acts)
    # 1. 両方の隠れる側を一度に詰める
    packed = np.zeros_like(acts)
    for r in range(n):
        for h in range(nh):
            a = acts[r, :, h]
            a = a[a != STAY]
            packed[r, : len(a), h] = a
    ok = final_keys(cfg, pool, ep, rows, packed) == target
    acts[ok] = packed[ok]
    n_packed = int(ok.sum())
    # 2. 残りは1歩ずつ前へ
    n_moves = 0
    for _ in range(T):
        moved = 0
        for t in range(T - 1, 0, -1):
            for h in range(nh):
                cand = np.flatnonzero((acts[:, t, h] != STAY) & (acts[:, t - 1, h] == STAY))
                if not len(cand):
                    continue
                trial = acts[cand].copy()
                trial[:, t - 1, h], trial[:, t, h] = trial[:, t, h], STAY
                good = final_keys(cfg, pool, ep, cand, trial) == target[cand]
                acts[cand[good]] = trial[good]
                moved += int(good.sum())
        n_moves += moved
        if not moved:
            break
    assert (final_keys(cfg, pool, ep, rows, acts) == target).all()
    return acts, n_packed, n_moves


def compact_batched(ep, max_rounds=64):
    """compact_part と同じ基準で、候補をまとめて遊び直す速い版。

    1回の遊び直しで、全手本の「行動を前の STAY の空白の先頭まで動かす」と「1歩だけ前へ動かす」
    候補を一度に試す。手本ごとに重ならない成功した候補をまとめて採用し、組み合わせで結果が
    変わった手本は最初の1つだけに戻す。2周目からは、前の周で変わった手本だけを試す。
    """
    cfg, pool = _setup()
    ns = int(ep["n_seekers"])
    acts = ep["actions"][:, :, ns:].astype(np.int64).copy()
    n, T, nh = acts.shape
    rows = np.arange(n)
    target = final_keys(cfg, pool, ep, rows, acts)
    packed = np.zeros_like(acts)
    for r in range(n):
        for h in range(nh):
            a = acts[r, :, h]
            a = a[a != STAY]
            packed[r, : len(a), h] = a
    ok = final_keys(cfg, pool, ep, rows, packed) == target
    acts[ok] = packed[ok]
    n_packed = int(ok.sum())
    active = rows[~ok]
    n_moves = 0
    for _ in range(max_rounds):
        if not len(active):
            break
        cand = []  # (r, h, t, dest)
        for r in active:
            for h in range(nh):
                a = acts[r, :, h]
                for t in np.flatnonzero(a[1:] != STAY) + 1:
                    if a[t - 1] != STAY:
                        continue
                    g = t - 1
                    while g > 0 and a[g - 1] == STAY:
                        g -= 1
                    cand.append((r, h, t, g))
                    if g < t - 1:
                        cand.append((r, h, t, t - 1))
        if not cand:
            break
        cand = np.array(cand, dtype=np.int64)
        trial = acts[cand[:, 0]].copy()
        i = np.arange(len(cand))
        trial[i, cand[:, 3], cand[:, 1]] = trial[i, cand[:, 2], cand[:, 1]]
        trial[i, cand[:, 2], cand[:, 1]] = STAY
        good = final_keys(cfg, pool, ep, cand[:, 0], trial) == target[cand[:, 0]]
        chosen = {}
        for (r, h, t, g), k in zip(cand, good, strict=True):
            if not k:
                continue
            used = chosen.setdefault(r, [])
            span = (h, g, t)
            if all(u[0] != h or u[2] < g or t < u[1] for u in used):
                used.append(span)
        if not chosen:
            break
        before = acts.copy()
        for r, spans in chosen.items():
            for h, g, t in spans:
                acts[r, g, h], acts[r, t, h] = acts[r, t, h], STAY
        changed = np.array(sorted(chosen))
        bad = changed[final_keys(cfg, pool, ep, changed, acts[changed]) != target[changed]]
        for r in bad:
            acts[r] = before[r]
            h, g, t = chosen[r][0]
            acts[r, g, h], acts[r, t, h] = acts[r, t, h], STAY
            chosen[r] = chosen[r][:1]
        n_moves += sum(len(v) for v in chosen.values())
        active = changed
    assert (final_keys(cfg, pool, ep, rows, acts) == target).all()
    return acts, n_packed, n_moves


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit", type=int, default=0, help="先頭の何本だけ試すか（0 = 全部）")
    args = p.parse_args()
    from wam_hide_and_seek.skills import PrepEpisodes, episodes_from_actions  # noqa: F401

    e = PrepEpisodes.load(args.inp)
    if args.limit:
        e = e.select(np.arange(args.limit))
    n = len(e.source)
    parts = np.array_split(np.arange(n), args.workers)
    t0 = time.time()
    data = []
    for idx in parts:
        d = {k: v[idx] for k, v in e.arrays().items()}
        d["n_seekers"] = e.n_seekers
        data.append(d)
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(compact_part, data))
    acts = np.concatenate([r[0] for r in res])
    n_packed = sum(r[1] for r in res)
    n_moves = sum(r[2] for r in res)
    print(f"{n} 本: 一度に詰められた {n_packed} 本、1歩ずつ前へ動かした回数 {n_moves}"
          f"（{time.time() - t0:.0f}秒）", flush=True)
    # 詰めた行動で、状態の記録も作り直す
    cfg, _ = _setup()
    from wam_hide_and_seek.envs import MapPool

    pool = MapPool.generate(cfg, 1, seed=0)
    starts = {
        "map_idx": np.zeros(n, dtype=np.int64),
        "walls": e.walls.copy(),
        "pos": e.pos[:, 0].astype(np.int64),
        "facing": e.facing[:, 0].astype(np.int64),
        "t": np.zeros(n, dtype=np.int64),
        "box_pos": e.box_pos[:, 0].astype(np.int64),
        "box_shape": e.box_shape.astype(np.int64),
        "box_locked": e.box_locked[:, 0].copy(),
        "held": e.held[:, 0].astype(np.int64),
    }
    out = episodes_from_actions(cfg, pool, starts, acts, source_tag=int(e.source[0]))
    for k in ("pos", "facing", "box_pos", "box_locked", "held"):
        assert (getattr(out, k)[:, -1] == getattr(e, k)[:, -1]).all(), k
    out.save(args.out)
    print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
