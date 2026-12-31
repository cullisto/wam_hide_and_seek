"""準備中の探索の道具: 置換表と、意味のない行動の削除。

準備中は鬼が動かないので、隠れる側の行動だけで次の状態が決まる。状態（全員の位置・向き、
箱の位置・固定、誰が何を持っているか）が同じなら、その先も完全に同じになる。

* 置換表: 各地図で、これまでに（前の歩で、またはこの歩で別の行が）たどり着いた状態に来た行を
  重複とみなし、まだ新しい状態に来た行の複製に置き換えて、計算を新しい状態に回す。
* 削除: 手本の行動を STAY に置き換えても準備の終わりの状態が変わらなければ消す。1つずつ
  消せるものを消したあと、同じ人の近い2つ（間が window 歩以内）を同時に消せるかも試す。
  閉じこもりかどうかは使わない。
"""

import numpy as np

from search_check import FIELDS
from wam_hide_and_seek.envs import VecHideAndSeek

STAY = 0


def state_keys(env):
    """各行の状態を bytes にしたもの（同じ状態なら同じ値）。"""
    s = env.state
    b = len(s.t)
    flat = np.concatenate(
        [s.pos.reshape(b, -1), s.facing, s.box_pos.reshape(b, -1), s.box_locked, s.held],
        axis=1,
    ).astype(np.int16)
    return [row.tobytes() for row in flat]


def transpose(env, hist, tables, k, rng):
    """置換表で重複した行を、同じ地図の新しい状態の行の複製に置き換える。

    tables は地図ごとの set。env.state と hist（行動の履歴）を並べ替え、新しい hist と
    重複した行の数を返す。
    """
    keys = state_keys(env)
    b = len(keys)
    new_idx = np.arange(b)
    n_dup = 0
    for m, table in enumerate(tables):
        fresh, dup = [], []
        for i in range(m * k, (m + 1) * k):
            if keys[i] in table:
                dup.append(i)
            else:
                table.add(keys[i])
                fresh.append(i)
        n_dup += len(dup)
        if dup and fresh:
            new_idx[dup] = rng.choice(fresh, size=len(dup))
    if n_dup:
        for f in FIELDS:
            setattr(env.state, f, getattr(env.state, f)[new_idx].copy())
        hist = hist[new_idx]
    return hist, n_dup


def final_keys(cfg, pool, starts, actions, batch=8192):
    """開始状態 starts（行ごと）から、隠れる側が actions (n, prep, nh) で準備を進めた後の状態。"""
    n = len(actions)
    keys = []
    for i in range(0, n, batch):
        st = {f: starts[f][i : i + batch] for f in FIELDS}
        m = len(st["t"])
        env = VecHideAndSeek(cfg, m, map_pool=pool, seed=0)
        env.reset()
        for f in FIELDS:
            setattr(env.state, f, st[f].copy())
        a = env.n_agents
        env._observe = lambda m=m, a=a: ({}, np.zeros((m, a, a), dtype=bool))
        full = np.zeros((m, a), dtype=np.int64)
        for t in range(cfg.prep_steps):
            full[:, ~env.is_seeker] = actions[i : i + batch, t]
            env.step(full)
        keys += state_keys(env)
    return keys


# 打ち消し合う行動の組（上と下、右と左、つかむと離す、固定と解除）。
INVERSE = {(1, 3), (3, 1), (2, 4), (4, 2), (5, 5), (6, 6)}


def prune(cfg, pool, starts, actions, window=6, max_rounds=10, pairs="all"):
    """手本 actions (n, prep, nh) から、準備の終わりの状態を変えない行動を STAY にする。

    pairs="inverse" なら、2つ同時に消す候補を打ち消し合う組だけに絞る（速い）。
    """
    acts = actions.astype(np.int64).copy()
    n, prep, nh = acts.shape
    target = final_keys(cfg, pool, starts, acts)

    def single_pass():
        changed = 0
        for t in range(prep):
            for h in range(nh):
                rows = np.flatnonzero(acts[:, t, h] != STAY)
                if not len(rows):
                    continue
                trial = acts[rows].copy()
                trial[:, t, h] = STAY
                keys = final_keys(cfg, pool, {f: starts[f][rows] for f in FIELDS}, trial)
                ok = np.array([k == target[r] for k, r in zip(keys, rows)])
                acts[rows[ok], t, h] = STAY
                changed += ok.sum()
        return changed

    removed = single_pass()
    for _ in range(max_rounds):
        # 同じ人の、間が window 歩以内の2つを同時に STAY にする候補を、全部まとめて試す。
        cand = []
        for r in range(n):
            for h in range(nh):
                ts = np.flatnonzero(acts[r, :, h] != STAY)
                for i, t1 in enumerate(ts):
                    for t2 in ts[i + 1 :]:
                        if t2 - t1 > window:
                            break
                        if pairs == "inverse" and (acts[r, t1, h], acts[r, t2, h]) not in INVERSE:
                            continue
                        cand.append((r, h, t1, t2))
        if not cand:
            break
        cand = np.array(cand)
        trial = acts[cand[:, 0]].copy()
        idx = np.arange(len(cand))
        trial[idx, cand[:, 2], cand[:, 1]] = STAY
        trial[idx, cand[:, 3], cand[:, 1]] = STAY
        keys = final_keys(cfg, pool, {f: starts[f][cand[:, 0]] for f in FIELDS}, trial)
        ok = np.array([k == target[r] for k, r in zip(keys, cand[:, 0])])
        if not ok.any():
            break
        # 手本ごとに、時刻の重ならない成功した組をまとめて消す。組どうしが影響し合って
        # 結果が変わった手本は、最初の1組だけに戻す。
        chosen = {}
        for (r, h, t1, t2), good in zip(cand, ok):
            if not good:
                continue
            used = chosen.setdefault(r, [])
            if all(t1 not in (u1, u2) and t2 not in (u1, u2) for _, u1, u2 in used):
                used.append((h, t1, t2))
        before = acts.copy()
        for r, pairs in chosen.items():
            for h, t1, t2 in pairs:
                acts[r, t1, h] = acts[r, t2, h] = STAY
        rows = np.array(sorted(chosen))
        keys = final_keys(cfg, pool, {f: starts[f][rows] for f in FIELDS}, acts[rows])
        for r, k in zip(rows, keys):
            if k != target[r]:
                acts[r] = before[r]
                h, t1, t2 = chosen[r][0]
                acts[r, t1, h] = acts[r, t2, h] = STAY
                chosen[r] = chosen[r][:1]
        removed += 2 * sum(len(v) for v in chosen.values())
        removed += single_pass()
    # 念のため、準備の終わりの状態が元と同じことを確かめる。
    assert final_keys(cfg, pool, starts, acts) == target
    return acts, removed


def prune_batched(cfg, pool, starts, actions, window=6, max_rounds=40):
    """prune と同じ基準で、候補をまとめて遊び直す速い版。

    1回の遊び直しで、全手本の「1つ消す」候補（と打ち消し合う2つの組）を一度に試す。
    手本ごとに成功した候補をまとめて消し、組み合わせで結果が変わった手本は最初の1つだけに戻す。
    小さな遊び直しを何百回も繰り返す prune より、環境を作る手間がずっと少ない。
    """
    acts = actions.astype(np.int64).copy()
    n, prep, nh = acts.shape
    target = np.array(final_keys(cfg, pool, starts, acts), dtype=object)
    sub = lambda rows: {f: starts[f][rows] for f in FIELDS}  # noqa: E731

    def attempt(cand):
        """cand: (r, h, t1, t2) の配列（t2 = -1 は1つだけ）。成功したものをまとめて消し、
        行動が消えた手本の番号を返す。"""
        if not len(cand):
            return set()
        trial = acts[cand[:, 0]].copy()
        idx = np.arange(len(cand))
        trial[idx, cand[:, 2], cand[:, 1]] = STAY
        two = cand[:, 3] >= 0
        trial[idx[two], cand[two, 3], cand[two, 1]] = STAY
        keys = np.array(final_keys(cfg, pool, sub(cand[:, 0]), trial), dtype=object)
        ok = keys == target[cand[:, 0]]
        chosen = {}
        for (r, h, t1, t2), good in zip(cand, ok):
            if not good:
                continue
            used = chosen.setdefault(r, [])
            times = {(h, t1)} | ({(h, t2)} if t2 >= 0 else set())
            if all(not (times & u) for u in used):
                used.append(times)
        if not chosen:
            return set()
        before = acts.copy()
        for r, items in chosen.items():
            for times in items:
                for h, t in times:
                    acts[r, t, h] = STAY
        rows = np.array(sorted(chosen))
        keys = np.array(final_keys(cfg, pool, sub(rows), acts[rows]), dtype=object)
        bad = rows[keys != target[rows]]
        for r in bad:
            acts[r] = before[r]
            for h, t in chosen[r][0]:
                acts[r, t, h] = STAY
            chosen[r] = chosen[r][:1]
        return set(chosen)

    # 2周目からは、前の周で行動が消えた手本だけを試し直す（変わらなかった手本の候補は、
    # また失敗するだけなので）。
    active = np.arange(n)
    for _ in range(max_rounds):
        mask = np.zeros(n, dtype=bool)
        mask[active] = True
        r_, t_, h_ = np.nonzero((acts != STAY) & mask[:, None, None])
        singles = np.stack([r_, h_, t_, np.full_like(r_, -1)], 1)
        got = attempt(singles)
        cand = []
        for r in active:
            for h in range(nh):
                ts = np.flatnonzero(acts[r, :, h] != STAY)
                for i, t1 in enumerate(ts):
                    for t2 in ts[i + 1 :]:
                        if t2 - t1 > window:
                            break
                        if (acts[r, t1, h], acts[r, t2, h]) in INVERSE:
                            cand.append((r, h, t1, t2))
        got |= attempt(np.array(cand, dtype=np.int64).reshape(-1, 4))
        if not got:
            break
        active = np.array(sorted(got))
    assert (np.array(final_keys(cfg, pool, starts, acts), dtype=object) == target).all()
    return acts, int((actions != STAY).sum() - (acts != STAY).sum())
