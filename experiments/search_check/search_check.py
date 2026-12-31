"""案1の下調べ: 学習なしで、隠れる側2人の準備中の行動列を探し、元の得点だけで選ぶ。

地図ごとに同じ開始状態から K 個の候補（準備32歩の2人の行動をランダムに決める）を作り、
準備の終わりに閉じこもっているかを記録する。追いかけっこの部分は学習済みの方策
（鬼も隠れる側も 2.5億の普通の2対2）に任せ、隠れる側の得点で候補を絞る:
  段階A: 全候補を1回ずつ -> 上位16を4回追加 -> 上位4を16回追加 -> 平均が最大のものを選ぶ。
閉じこもり（固定あり/なし）の候補は、比較のため全部21回評価する。
地図を少しずつ処理し、塊ごとに npz を書く（途中から再開できる）。
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from wam_hide_and_seek.envs import MapPool, VecHideAndSeek
from wam_hide_and_seek.envs.box_stats import reachable
from wam_hide_and_seek.evaluation import EVAL_MAP_SEED, load_run

FIELDS = ("map_idx", "walls", "pos", "facing", "t", "box_pos", "box_shape", "box_locked", "held")


def snapshot(env):
    return {f: getattr(env.state, f).copy() for f in FIELDS}


def restore(env, snap, idx):
    for f in FIELDS:
        setattr(env.state, f, snap[f][idx].copy())


def team_tensors(obs, team):
    g, v = obs["grid"][:, team], obs["vector"][:, team]
    return (
        torch.from_numpy(g.reshape(-1, *g.shape[2:]))[None],
        torch.from_numpy(v.reshape(-1, v.shape[-1]))[None],
    )


def cut_off(env, only_locked):
    """各環境で、鬼が歩いて行けない隠れる側の人数 (B,)。"""
    s = env.state
    cells = env.box_cells(s.box_pos, s.box_shape)
    free = ~s.walls.copy()
    b, c = np.nonzero(s.box_locked[:, env.cell_box] | (not only_locked))
    free[b, cells[b, c, 0], cells[b, c, 1]] = False
    rows = np.arange(len(free))[:, None]
    start = np.zeros_like(free)
    start[rows, s.pos[:, env.is_seeker, 0], s.pos[:, env.is_seeker, 1]] = True
    h = s.pos[:, ~env.is_seeker]
    return (~reachable(free, start)[rows, h[..., 0], h[..., 1]]).sum(axis=1)


@torch.no_grad()
def act(policy, obs, team, state):
    g, v = team_tensors(obs, team)
    logits, _, state = policy(g, v, state)
    a = torch.multinomial(logits[0].softmax(-1), 1)[:, 0]
    return a.numpy().reshape(len(obs["grid"]), -1), state


@torch.no_grad()
def playout(env_cfg, pool, seeker, hider, snap, s_state, h_state, idx, after, seed):
    """準備の終わりの状態 snap[idx] から最後まで1回遊び、隠れる側の得点 (len(idx),) を返す。"""
    env = VecHideAndSeek(env_cfg, len(idx), map_pool=pool, seed=seed)
    env.reset()
    restore(env, snap, idx)
    obs, _ = env._observe()
    ns, nh = env_cfg.n_seekers, env_cfg.n_hiders
    ss = s_state[:, (idx[:, None] * ns + np.arange(ns)).ravel()].clone()
    hs = h_state[:, (idx[:, None] * nh + np.arange(nh)).ravel()].clone()
    torch.manual_seed(seed)
    total = np.zeros(len(idx))
    for _ in range(env_cfg.max_steps - env_cfg.prep_steps):
        actions = np.zeros((len(idx), env.n_agents), dtype=np.int64)
        actions[:, env.is_seeker], ss = act(seeker, obs, env.is_seeker, ss)
        if after == "policy":
            actions[:, ~env.is_seeker], hs = act(hider, obs, ~env.is_seeker, hs)
        obs, rewards, *_ = env.step(actions)
        total += rewards[:, ~env.is_seeker][:, 0]
    return total


def batched(fn, idx, batch, seed):
    out = np.zeros(len(idx))
    for j, i in enumerate(range(0, len(idx), batch)):
        out[i : i + batch] = fn(idx[i : i + batch], seed * 1000 + j)
    return out


@torch.no_grad()
def run_chunk(env_cfg, pool, seeker, hider, n_maps, k, after, seed, batch):
    b = n_maps * k
    env = VecHideAndSeek(env_cfg, b, map_pool=pool, seed=seed)
    env.reset()
    first = np.repeat(np.arange(n_maps) * k, k)
    for f in FIELDS:
        setattr(env.state, f, getattr(env.state, f)[first].copy())
    obs, _ = env._observe()
    torch.manual_seed(seed)
    ss = seeker.initial_state(b * env_cfg.n_seekers)
    hs = hider.initial_state(b * env_cfg.n_hiders)
    rng = np.random.default_rng(seed)
    for _ in range(env_cfg.prep_steps):
        actions = np.zeros((b, env.n_agents), dtype=np.int64)
        _, ss = act(seeker, obs, env.is_seeker, ss)  # 鬼は止まっているが内部状態は進める
        _, hs = act(hider, obs, ~env.is_seeker, hs)
        actions[:, ~env.is_seeker] = rng.integers(0, env.n_actions, size=(b, env_cfg.n_hiders))
        obs, *_ = env.step(actions)
    sheltered = cut_off(env, only_locked=True)
    closed = cut_off(env, only_locked=False)
    locked = env.state.box_locked.sum(axis=1)
    snap = snapshot(env)

    def play(idx, s):
        return playout(env_cfg, pool, seeker, hider, snap, ss, hs, idx, after, s)

    # 段階A〜C（地図ごとに上位を残す）。scores[i] は候補 i の得点の合計、counts は回数。
    scores, counts = np.zeros(b), np.zeros(b, dtype=int)

    def add(idx, reps, tag):
        rows = np.repeat(idx, reps)
        np.add.at(scores, rows, batched(play, rows, batch, seed * 10 + tag))
        np.add.at(counts, rows, 1)

    add(np.arange(b), 1, 1)
    score1 = scores.copy()
    means = lambda: scores / np.maximum(counts, 1)  # noqa: E731
    grouped = lambda m: m.reshape(n_maps, k)  # noqa: E731
    top16 = (np.argsort(-grouped(means()), axis=1)[:, :16] + np.arange(n_maps)[:, None] * k).ravel()
    add(top16, 4, 2)
    m = np.full(b, -np.inf)
    m[top16] = means()[top16]
    top4 = (np.argsort(-grouped(m), axis=1)[:, :4] + np.arange(n_maps)[:, None] * k).ravel()
    # 閉じこもりの候補も、比較のため同じ21回にそろえる。
    special = np.flatnonzero((closed == env_cfg.n_hiders) | (sheltered == env_cfg.n_hiders))
    extra4 = np.setdiff1d(special, top16)
    add(extra4, 4, 3)
    full = np.union1d(top4, special)
    add(full, 16, 4)
    m = np.full(b, -np.inf)
    m[top4] = means()[top4]
    pick = grouped(m).argmax(axis=1) + np.arange(n_maps) * k
    return dict(
        sheltered=sheltered, closed=closed, locked=locked, score1=score1,
        scores=scores, counts=counts, pick=pick, top16=top16, top4=top4,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--maps", type=int, default=500)
    p.add_argument("--chunk-maps", type=int, default=32)
    p.add_argument("--cands", type=int, default=64)
    p.add_argument("--after", choices=("policy", "stay"), default="policy")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", required=True)
    p.add_argument("--max-chunks", type=int, default=10**9)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    env_cfg, policies = load_run(args.run)
    seeker = next(iter(policies["seeker"].values()))
    hider = next(iter(policies["hider"].values()))
    for net in (seeker, hider):
        net.eval()
    pool = MapPool.generate(env_cfg, 1000, seed=EVAL_MAP_SEED)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_chunks = -(-args.maps // args.chunk_maps)
    done = 0
    for c in range(args.part, n_chunks, args.parts):
        f = out / f"chunk{c:03d}.npz"
        if f.exists():
            continue
        if done >= args.max_chunks:
            break
        t0 = time.time()
        res = run_chunk(
            env_cfg, pool, seeker, hider, args.chunk_maps, args.cands, args.after, 10 + c,
            args.batch,
        )
        np.savez(f, **res)
        done += 1
        print(f"chunk {c}: {time.time() - t0:.1f}s, both sheltered "
              f"{(res['sheltered'] == 2).sum()}, both closed {(res['closed'] == 2).sum()}",
              flush=True)


if __name__ == "__main__":
    main()
