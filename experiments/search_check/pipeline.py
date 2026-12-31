"""案1を小さく通す: 探索 -> 元の得点で選ぶ -> 隠れる側の方策に覚えさせる -> 評価。

  search   : 学習用の地図で、準備32歩の隠れる側2人の行動列を枝分かれ（箱の配置の珍しさ）で作る。
  select   : 候補を学習済みの方策どうしで遊ばせ、隠れる側の得点だけで地図ごとに1つ選ぶ。
             同じ開始状態から、元の方策に準備もさせた得点（比べる基準）も測る。
  distill  : 選んだ行動列が元の方策より良かった地図だけを手本にし、隠れる側の方策を
             手本の行動に近づける（準備は手本の行動、追いかけっこは元の方策の行動）。
  evaluate : 評価用の地図で、元の方策と覚えさせた方策を同じ鬼と対戦させて比べる。

閉じこもりかどうか（closed, sheltered）は記録するだけで、選ぶことにも覚えさせることにも使わない。
"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from branch_check import cell_keys
from prep_tools import prune, state_keys, transpose
from search_check import FIELDS, cut_off
from wam_hide_and_seek.envs import MapPool, VecHideAndSeek
from wam_hide_and_seek.evaluation import EVAL_MAP_SEED, load_run, play_match

TRAIN_MAP_SEED = 0  # 2.5億の学習と同じ地図（seed 0、1000枚）


def load(run, device):
    cfg, policies = load_run(run, device=device)
    seeker = next(iter(policies["seeker"].values())).eval()
    hider = next(iter(policies["hider"].values())).eval()
    return cfg, seeker, hider


def env_from(cfg, pool, starts, seed):
    n = len(starts["t"])
    env = VecHideAndSeek(cfg, n, map_pool=pool, seed=seed)
    env.reset()
    for f in FIELDS:
        setattr(env.state, f, starts[f].copy())
    return env


def take(states, idx):
    return {f: states[f][idx] for f in FIELDS}


# --- search ---------------------------------------------------------------------------


def search(args):
    cfg, _, _ = load(args.run, "cpu")
    pool = MapPool.generate(cfg, 1000, seed=TRAIN_MAP_SEED)
    out = Path(args.out) / "search"
    out.mkdir(parents=True, exist_ok=True)
    m_, k = args.chunk_maps, args.cands
    b, nh, prep = m_ * k, cfg.n_hiders, cfg.prep_steps
    for c in range(args.part, -(-args.maps // m_), args.parts):
        f = out / f"chunk{c:03d}.npz"
        if f.exists():
            continue
        t0 = time.time()
        env = VecHideAndSeek(cfg, b, map_pool=pool, seed=1000 + c)
        env.reset()
        first = np.repeat(np.arange(m_) * k, k)
        for name in FIELDS:
            setattr(env.state, name, getattr(env.state, name)[first].copy())
        starts = take({n: getattr(env.state, n) for n in FIELDS}, np.arange(m_) * k)
        starts = {n: v.copy() for n, v in starts.items()}
        closed0 = cut_off(env, only_locked=False)[::k]
        a = env.n_agents
        env._observe = lambda b=b, a=a: ({}, np.zeros((b, a, a), dtype=bool))
        rng = np.random.default_rng(1000 + c)
        hist = np.zeros((b, prep, nh), dtype=np.int8)
        archives = [dict() for _ in range(m_)]
        tables = [set() for _ in range(m_)]
        if args.tt:
            for m, key in enumerate(state_keys(env)[::k]):
                tables[m].add(key)
        for t in range(prep):
            if t > 0 and t % args.every == 0:
                keys = cell_keys(env, "box")
                new_idx = np.empty(b, dtype=np.int64)
                for m in range(m_):
                    ks = keys[m * k : (m + 1) * k]
                    for key in ks:
                        archives[m][key] = archives[m].get(key, 0) + 1
                    w = np.array([1 / np.sqrt(archives[m][key]) for key in ks])
                    new_idx[m * k : (m + 1) * k] = m * k + rng.choice(k, size=k, p=w / w.sum())
                for name in FIELDS:
                    setattr(env.state, name, getattr(env.state, name)[new_idx].copy())
                hist = hist[new_idx]
            actions = np.zeros((b, a), dtype=np.int64)
            actions[:, ~env.is_seeker] = rng.integers(0, env.n_actions, size=(b, nh))
            hist[:, t] = actions[:, ~env.is_seeker]
            env.step(actions)
            if args.tt:
                hist, _ = transpose(env, hist, tables, k, rng)
        s = env.state
        flat = np.concatenate(
            [s.pos.reshape(b, -1), s.box_pos.reshape(b, -1), s.box_locked.astype(np.int64)], axis=1
        )
        # 同じ最終状態になった行動列は1つにまとめる（地図ごと）。
        keep = []
        for m in range(m_):
            seen = set()
            for i in range(m * k, (m + 1) * k):
                h = flat[i].tobytes()
                if h not in seen:
                    seen.add(h)
                    keep.append(i)
        keep = np.array(keep)
        np.savez(
            f,
            **{f"start_{n}": v for n, v in starts.items()},
            closed0=closed0,
            cand_map=keep // k,
            actions=hist[keep],
            closed=cut_off(env, only_locked=False)[keep],
            sheltered=cut_off(env, only_locked=True)[keep],
        )
        print(f"search chunk {c}: {time.time() - t0:.1f}s, {len(keep)} candidates", flush=True)


def load_search(path):
    z = np.load(path)
    starts = {n: z[f"start_{n}"] for n in FIELDS}
    return z, starts


# --- playing --------------------------------------------------------------------------


@torch.no_grad()
def act(policy, obs, team, state, device):
    g, v = obs["grid"][:, team], obs["vector"][:, team]
    g = torch.from_numpy(g.reshape(-1, *g.shape[2:]))[None].to(device)
    v = torch.from_numpy(v.reshape(-1, v.shape[-1]))[None].to(device)
    logits, _, state = policy(g, v, state)
    a = torch.multinomial(logits[0].softmax(-1), 1)[:, 0]
    return a.cpu().numpy().reshape(len(obs["grid"]), -1), state


@torch.no_grad()
def play(cfg, pool, seeker, hider, starts, rows, prep_actions, seed, device, record=False):
    """starts[rows] から1試合ずつ遊ぶ。prep_actions (n, prep, nh) があれば準備中の隠れる側はそれに従う。

    返り値は隠れる側の得点 (n,)。record なら隠れる側の観測と行動も返す。
    """
    env = env_from(cfg, pool, take(starts, rows), seed)
    obs, _ = env._observe()
    n = len(rows)
    ss = seeker.initial_state(n * cfg.n_seekers, device)
    hs = hider.initial_state(n * cfg.n_hiders, device)
    torch.manual_seed(seed)
    total = np.zeros(n)
    rec = {"grid": [], "vector": [], "action": []}
    for t in range(cfg.max_steps):
        actions = np.zeros((n, env.n_agents), dtype=np.int64)
        actions[:, env.is_seeker], ss = act(seeker, obs, env.is_seeker, ss, device)
        actions[:, ~env.is_seeker], hs = act(hider, obs, ~env.is_seeker, hs, device)
        if prep_actions is not None and t < cfg.prep_steps:
            actions[:, ~env.is_seeker] = prep_actions[:, t]
        if record:
            rec["grid"].append(obs["grid"][:, ~env.is_seeker].copy())
            rec["vector"].append(obs["vector"][:, ~env.is_seeker].copy())
            rec["action"].append(actions[:, ~env.is_seeker].copy())
        obs, rewards, *_ = env.step(actions)
        total += rewards[:, ~env.is_seeker][:, 0]
    if record:
        return total, {k: np.stack(v) for k, v in rec.items()}  # (T, n, nh, ...)
    return total


def play_many(cfg, pool, seeker, hider, starts, rows, prep_actions, seed, device, batch):
    out = np.zeros(len(rows))
    for j, i in enumerate(range(0, len(rows), batch)):
        pa = None if prep_actions is None else prep_actions[i : i + batch]
        out[i : i + batch] = play(
            cfg, pool, seeker, hider, starts, rows[i : i + batch], pa, seed * 1000 + j, device
        )
    return out


# --- select ---------------------------------------------------------------------------


def select(args):
    torch.set_num_threads(args.threads)
    cfg, seeker, hider = load(args.run, args.device)
    pool = MapPool.generate(cfg, 1000, seed=TRAIN_MAP_SEED)
    out = Path(args.out) / "select"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((Path(args.out) / "search").glob("chunk*.npz"))
    for c, path in enumerate(files):
        if c % args.parts != args.part:
            continue
        f = out / path.name
        if f.exists():
            continue
        t0 = time.time()
        z, starts = load_search(path)
        cand_map, acts = z["cand_map"], z["actions"].astype(np.int64)
        n, n_maps = len(cand_map), len(z["closed0"])
        rng = np.random.default_rng(c)
        scores, counts = np.zeros(n), np.zeros(n, dtype=int)

        def add(idx, reps, tag):
            rows = np.repeat(idx, reps)
            s = play_many(cfg, pool, seeker, hider, starts, cand_map[rows], acts[rows],
                          c * 10 + tag, args.device, args.batch)
            np.add.at(scores, rows, s)
            np.add.at(counts, rows, 1)

        def top(idx_all, values, size):
            keep = []
            for m in range(n_maps):
                idx = idx_all[cand_map[idx_all] == m]
                order = np.lexsort((rng.random(len(idx)), -values[idx]))  # 同点は無作為に
                keep.append(idx[order[:size]])
            return np.concatenate(keep)

        add(np.arange(n), 1, 1)
        score1 = scores.copy()
        a_idx = top(np.arange(n), score1, args.top_a)
        add(a_idx, args.reps_b, 2)
        b_idx = top(a_idx, scores / np.maximum(counts, 1), args.top_b)
        add(b_idx, args.reps_c, 3)
        mean = scores / np.maximum(counts, 1)
        pick = top(b_idx, mean, 1)
        reps = 1 + args.reps_b + args.reps_c
        base_rows = np.repeat(np.arange(n_maps), reps)
        base = play_many(cfg, pool, seeker, hider, starts, base_rows, None, c * 10 + 4,
                         args.device, args.batch).reshape(n_maps, reps).mean(axis=1)
        np.savez(f, score1=score1, mean=mean, counts=counts, pick=pick, base=base)
        print(f"select {path.name}: {time.time() - t0:.1f}s, pick {mean[pick].mean():+.1f} "
              f"vs base {base.mean():+.1f}", flush=True)


# --- distill --------------------------------------------------------------------------


def gather(args):
    """選んだ行動列のうち、元の方策より良かった地図の手本を集める。"""
    demos = []
    for path in sorted((Path(args.out) / "select").glob("chunk*.npz")):
        sel = np.load(path)
        z, starts = load_search(Path(args.out) / "search" / path.name)
        gain = sel["mean"][sel["pick"]] - sel["base"]
        rng = np.random.default_rng(len(demos))
        cand_map = z["cand_map"]
        for m, i in enumerate(sel["pick"]):
            if args.demo == "random":  # 比べる相手: 得点で選ばず、同じ地図の候補から無作為に1本
                i = rng.choice(np.flatnonzero(cand_map == m))
            demos.append(dict(
                file=path.name, map=m, cand=i, gain=gain[m], pick_mean=sel["mean"][i],
                base=sel["base"][m], closed=z["closed"][i], sheltered=z["sheltered"][i],
                closed0=z["closed0"][m],
            ))
    return demos


def distill(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    cfg, seeker, hider = load(args.run, "cpu")
    pool = MapPool.generate(cfg, 1000, seed=TRAIN_MAP_SEED)
    demos = [d for d in gather(args) if d["gain"] > args.margin]
    print(f"手本 {len(demos)} 地図（新しく2人とも囲まれたもの "
          f"{sum(d['closed'] == 2 and d['closed0'] < 2 for d in demos)}）", flush=True)
    grids, vectors, actions = [], [], []
    by_file = {}
    for d in demos:
        by_file.setdefault(d["file"], []).append(d)
    removed = kept = 0
    for name, ds in by_file.items():
        z, starts = load_search(Path(args.out) / "search" / name)
        rows = np.array([d["map"] for d in ds])
        pa = z["actions"][[d["cand"] for d in ds]].astype(np.int64)
        if args.prune:
            before = (pa != 0).sum()
            pa, _ = prune(cfg, pool, {f: v[rows] for f, v in starts.items()}, pa)
            removed += before - (pa != 0).sum()
            kept += (pa != 0).sum()
        _, rec = play(cfg, pool, seeker, hider, starts, rows, pa, 7, "cpu", record=True)
        grids.append(rec["grid"])
        vectors.append(rec["vector"])
        actions.append(rec["action"])
    if args.prune:
        print(f"削除: STAY 以外の行動 {removed + kept} のうち {removed} を消した", flush=True)
    # (T, n, nh, ...) -> (T, n * nh, ...)
    grid = np.concatenate(grids, axis=1)
    grid = grid.reshape(grid.shape[0], -1, *grid.shape[3:])
    vector = np.concatenate(vectors, axis=1)
    vector = vector.reshape(vector.shape[0], -1, vector.shape[-1])
    action = np.concatenate(actions, axis=1).reshape(grid.shape[0], -1)
    n_seq = grid.shape[1]
    perm = np.random.default_rng(0).permutation(n_seq // 2) * 2  # 地図ごとに2人まとめて分ける
    n_val = max(2, len(perm) // 10)
    val = np.concatenate([perm[:n_val], perm[:n_val] + 1])
    tr = np.concatenate([perm[n_val:], perm[n_val:] + 1])
    weight = torch.ones(grid.shape[0])
    if args.prep_only:
        weight[cfg.prep_steps :] = 0
    student = copy.deepcopy(hider).train()
    opt = torch.optim.Adam(student.parameters(), lr=args.lr)

    def loss_on(idx, net):
        g = torch.from_numpy(grid[:, idx])
        v = torch.from_numpy(vector[:, idx])
        y = torch.from_numpy(action[:, idx])
        logits, _, _ = net(g, v, net.initial_state(len(idx)))
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
        ce = ce.reshape(y.shape)
        prep = ce[: cfg.prep_steps].mean()
        chase = ce[cfg.prep_steps :].mean()
        return (ce * weight[:, None]).sum() / (weight.sum() * len(idx)), prep, chase

    with torch.no_grad():
        _, p0, c0 = loss_on(val, hider)
    print(f"元の方策の val: 準備 {p0:.3f} 追いかけ {c0:.3f}", flush=True)
    rng = np.random.default_rng(1)
    for ep in range(args.epochs):
        order = rng.permutation(tr)
        for i in range(0, len(order), args.minibatch):
            loss, _, _ = loss_on(order[i : i + args.minibatch], student)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
            opt.step()
        with torch.no_grad():
            _, p, ch = loss_on(val, student)
            _, pt, _ = loss_on(tr[: min(len(tr), 256)], student)
        print(f"epoch {ep}: train 準備 {pt:.3f} / val 準備 {p:.3f} 追いかけ {ch:.3f}", flush=True)
    tag = args.demo + ("_pruned" if args.prune else "")
    torch.save(student.state_dict(), Path(args.out) / f"student_{tag}.pt")


# --- evaluate -------------------------------------------------------------------------


def evaluate(args):
    torch.set_num_threads(args.threads)
    cfg, seeker, hider = load(args.run, args.device)
    pool = MapPool.generate(cfg, 1000, seed=EVAL_MAP_SEED)
    if args.which != "original":
        hider = copy.deepcopy(hider)
        hider.load_state_dict(torch.load(Path(args.out) / f"student_{args.which}.pt"))
        hider.eval()
    r = play_match(seeker, hider, cfg, pool, episodes=args.episodes, seed=args.seed,
                   device=args.device)
    st = r.box_stats
    line = (f"{args.which}: 見つかる割合 {r.seen_rate * 100:.1f}%（±{r.return_stderr / 48 / 2 * 100:.1f}）"
            f" closed_prep {st['closed_prep'] * 100:.2f}% sheltered_prep "
            f"{st['sheltered_prep'] * 100:.2f}% closed_end {st['closed_end'] * 100:.2f}% "
            f"sheltered_end {st['sheltered_end'] * 100:.2f}% 運搬 {st['hider_carry']:.2f} "
            f"固定(準備) {st['locked_prep']:.2f}")
    print(line, flush=True)
    with open(Path(args.out) / "evaluate.txt", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("search", "select", "distill", "evaluate"))
    p.add_argument("--run", default="output/aiexp_team/"
                   "rooms14_box6_prep32_big_g998_view10c135_2v2_seed0_250M")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    # search
    p.add_argument("--maps", type=int, default=256)
    p.add_argument("--chunk-maps", type=int, default=16)
    p.add_argument("--cands", type=int, default=128)
    p.add_argument("--every", type=int, default=4)
    # select
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--top-a", type=int, default=16)
    p.add_argument("--reps-b", type=int, default=4)
    p.add_argument("--top-b", type=int, default=4)
    p.add_argument("--reps-c", type=int, default=16)
    # distill
    p.add_argument("--margin", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minibatch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--prep-only", action="store_true")
    p.add_argument("--demo", choices=("picked", "random"), default="picked")
    p.add_argument("--prune", action="store_true", help="手本から意味のない行動を消す")
    p.add_argument("--tt", action="store_true", help="search で置換表を使う")
    # evaluate
    p.add_argument("--which", default="picked", help="original か student_<名前>.pt の名前")
    p.add_argument("--episodes", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    {"search": search, "select": select, "distill": distill, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
