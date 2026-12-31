"""GA で準備の手順を改良する探索（evolve_eval.py の続き。珍しさは使わず、得点だけで選ぶ）。

候補64本・対戦192回/地図、世代0（VAE から24本）、評価の乱数は evolve_eval.py と同じ。
エリート: これまでの候補はすべて残し、上位8本を遊び直して、得点の高い4本を親にする。
子の作り方（親の行動のうち、変えないところは次のどちらかで再現する。符号のある歩は、符号と乱数から
復号器で動かし、付け足しで固めた歩は、行動そのものを再生する）:
  付け足し   : 親の意味のない行動を消して前に詰め（終わりの状態は同じ）、1人か2人の空いた後ろに
               だけ、VAE から新しい符号を入れる。親が作った盤面を壊しにくい
  引き直し   : 8個の区間のうち1〜2個を引き直す。後ろの区間ほど選ばれやすい（1:2:3:4）
  組み合わせ : 1人目は親1、2人目は親2
  突然変異   : 1人分の手順をまるごと VAE から引き直す
--modes: append（付け足しだけ）、ga（付け足し4・引き直し3・組み合わせ2・突然変異1 の割合）

使い方: python evolve_ga.py OUT --skill skill_vae.pt --starts branch/loop8s [--modes append ga]
"""

import argparse
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as pl  # noqa: E402
from planner_eval import REPS, RUN, load_dir  # noqa: E402
from search_check import FIELDS, cut_off  # noqa: E402
from wam_hide_and_seek.skills import SkillVAE  # noqa: E402
from wam_hide_and_seek.skills.board import render_env  # noqa: E402

N0, N_CHILD, GENS = 24, 20, 2
TOP_REFRESH, REFRESH, PARENTS = 8, 2, 4
FINAL = ((8, 4), (4, 16))
OVERSAMPLE = 3  # 同じ最終状態の子を除いても本数がそろうように、多めに作る（遊ばせるのは N_CHILD 本）


def draw(logits, u):
    """累積確率に乱数 u を当てて1つ選ぶ。同じ logits と u なら必ず同じものになる。"""
    c = logits.double().softmax(-1).cumsum(-1)
    return (c < u[..., None] * c[..., -1:]).sum(-1).clamp(max=logits.shape[-1] - 1)


OPS = ("新規", "引き直し", "組み合わせ", "付け足し", "突然変異")
MIX = {"append": (0, 0, 0, 1.0, 0), "ga": (0, 0.3, 0.2, 0.4, 0.1)}
DRAW, HOLD = -1, -2  # zin: この歩で符号を引く / 前の歩の符号を使い続ける
MIN_ROOM = 4  # 付け足しに要る、空いた歩の数


@torch.no_grad()
def rollout(cfg, pool, model, starts, rows, forced, zin, u, uc, device, batch):
    """準備の32歩を動かす。forced >= 0 の歩はその行動、-1 の歩は復号器（符号は zin、乱数は u）。"""
    out = {k: [] for k in ("zc", "actions", "final", "bucket", "closed", "sheltered")}
    S = cfg.n_seekers
    for i in range(0, len(rows), batch):
        r = rows[i : i + batch]
        n, nh = len(r), cfg.n_hiders
        env = pl.env_from(cfg, pool, pl.take(starts, r), 0)
        a = env.n_agents
        env._observe = lambda n=n, a=a: ({}, np.zeros((n, a, a), dtype=bool))
        fo, zi = forced[i : i + batch], zin[i : i + batch]
        ut = torch.as_tensor(u[i : i + batch], device=device)
        uct = torch.as_tensor(uc[i : i + batch], device=device)
        held = np.full((n, nh), -1)
        acts = np.zeros((n, cfg.prep_steps, nh), dtype=np.int64)
        zc = np.full((n, cfg.prep_steps, nh), -1)
        for t in range(cfg.prep_steps):
            act, dec = fo[:, t].copy(), fo[:, t] < 0
            if dec.any():
                views = [render_env(env, torch.full((n,), j, device=device)) for j in range(S, a)]
                grid, vec = (torch.stack(x, 1).flatten(0, 1) for x in zip(*views, strict=True))
                new = dec & (zi[:, t] == DRAW)
                if new.any():
                    k = torch.as_tensor(np.flatnonzero(new.reshape(-1)), device=device)
                    held[new] = draw(model.prior(grid[k], vec[k]), uct[:, t].flatten()[k]).cpu().numpy()
                held = np.where(dec & (zi[:, t] >= 0), zi[:, t], held)
                assert (held[dec] >= 0).all()
                z = model.code_vector(
                    torch.as_tensor(np.maximum(held, 0).reshape(-1), device=device)).to(grid)
                got = draw(model.decode(grid, vec, z), ut[:, t].flatten()).view(n, nh).cpu().numpy()
                act = np.where(dec, got, act)
                zc[:, t] = np.where(dec, held, -1)
            acts[:, t] = act
            full = np.zeros((n, a), dtype=np.int64)
            full[:, ~env.is_seeker] = act
            env.step(full)
        s = env.state
        cell = s.pos[:, ~env.is_seeker].astype(np.int64) // 4
        cell = np.sort(cell[..., 0] * 4 + cell[..., 1], axis=1)
        out["zc"].append(zc)
        out["actions"].append(acts)
        out["final"].append(np.concatenate(
            [s.pos.reshape(n, -1), s.box_pos.reshape(n, -1), s.box_locked], 1).astype(np.int8))
        out["bucket"].append(cell[:, 0] * 16 + cell[:, 1])
        out["closed"].append(cut_off(env, only_locked=False))
        out["sheltered"].append(cut_off(env, only_locked=True))
    return {k: np.concatenate(v) for k, v in out.items()}


def tidy_part(args):
    """意味のない行動を消して前に詰める（準備の終わりの状態は変わらない）。"""
    import compact
    from prep_tools import prune_batched

    run, starts, acts = args
    torch.set_num_threads(1)
    cfg = pl.load(run, "cpu")[0]
    pool = pl.MapPool.generate(cfg, 1, seed=0)  # 壁は starts から取るので、地図の中身は使わない
    starts = {**starts, "map_idx": np.zeros_like(starts["map_idx"])}
    acts = prune_batched(cfg, pool, starts, acts)[0]
    compact._setup = lambda: (cfg, pool)
    ep = {f: starts[f][:, None] for f in ("pos", "facing", "box_pos", "box_locked", "held")}
    ep |= {f: starts[f] for f in ("walls", "box_shape")} | {"n_seekers": cfg.n_seekers}
    ep["actions"] = np.concatenate([np.zeros((*acts.shape[:2], cfg.n_seekers), dtype=np.int64), acts], 2)
    return compact.compact_batched(ep)[0]


def tidy(ex, workers, run, starts, rows, acts):
    parts = np.array_split(np.arange(len(rows)), workers)
    return np.concatenate(list(ex.map(
        tidy_part, [(run, pl.take(starts, rows[p]), acts[p]) for p in parts if len(p)])))


def fresh(rng, n, shape):
    """VAE から新しく引く手順（乱数の順番は evolve_eval.py と同じ）。"""
    prep, chunks, nh, H = shape
    u, uc = rng.random((n, prep, nh)), rng.random((n, chunks, nh)).repeat(H, 1)
    zin = np.full((n, prep, nh), HOLD)
    zin[:, ::H] = DRAW
    return np.full((n, prep, nh), -1), zin, u, uc


def children(mode, pop, parents, tidied, rng, n_maps, k, shape):
    """地図ごとに k 本の子。forced, zin, u, uc と、作り方（OPS の番号）、親を返す。"""
    n = n_maps * k
    prep, chunks, nh, H = shape
    rows = np.repeat(np.arange(n_maps), k)
    forced, zin, u, uc = fresh(rng, n, shape)
    op, par = np.zeros(n, dtype=int), np.full((n, 2), -1)
    if mode == "fresh":
        return rows, forced, zin, u, uc, op, par
    late = np.repeat(np.arange(1, chunks + 1), nh) / (nh * chunks * (chunks + 1) / 2)

    def inherit(i, h, p):
        """子 i の h 人目を、親 p の h 人目と同じにする。"""
        z = pop["zc"][p][:, h]
        zin[i, :, h] = z
        forced[i, :, h] = np.where(z >= 0, -1, pop["actions"][p][:, h])
        u[i, :, h] = pop["u"][p][:, h]

    for i in range(n):
        ps = parents[rows[i]]
        o = rng.choice(len(OPS), p=MIX[mode])
        p = q = rng.choice(ps)
        if o == 2 and len(ps) > 1:
            q = rng.choice(ps[ps != p])
        elif o == 2:
            o = 1
        if o == 3:
            t_acts = tidied[p]
            end = np.array([np.max(np.flatnonzero(t_acts[:, h]), initial=-1) + 1 for h in range(nh)])
            ok = np.flatnonzero(prep - end >= MIN_ROOM)
            if len(ok) == 0:
                o = 1
            else:
                who = ok if len(ok) == nh and rng.random() < 1 / 3 else [rng.choice(ok)]
                forced[i], zin[i] = t_acts, HOLD
                for h in who:
                    forced[i, end[h] :, h] = -1
                    zin[i, end[h] :: H, h] = DRAW
                    # 符号を引く乱数は歩ごとに別にする（uc は区間ごとに同じ値なので）
                    uc[i, :, h] = rng.random(prep)
        if o in (1, 2, 4):
            old_u = u[i].copy()
            for h, src in enumerate((p, q)):
                inherit(i, h, src)
            if o == 1:
                for g in rng.choice(chunks * nh, rng.integers(1, 3), replace=False, p=late):
                    c, h = divmod(g, nh)
                    w = slice(c * H, (c + 1) * H)
                    forced[i, w, h], zin[i, w, h], u[i, w, h] = -1, HOLD, old_u[w, h]
                    zin[i, c * H, h] = DRAW
            if o == 4:
                h = rng.integers(nh)
                forced[i, :, h], zin[i, :, h], u[i, :, h] = -1, HOLD, old_u[:, h]
                zin[i, ::H, h] = DRAW
        op[i], par[i] = o, (p, q)
    return rows, forced, zin, u, uc, op, par


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--skill", required=True)
    p.add_argument("--starts", required=True, help="開始状態を取る branch_check の出力")
    p.add_argument("--modes", nargs="+", default=["append", "ga"])
    p.add_argument("--maps", type=int, default=256)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--run", default=RUN)
    p.add_argument("--seeker")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, seeker, hider = pl.load(args.run, args.device)
    if args.seeker:
        seeker.load_state_dict(torch.load(args.seeker, map_location=args.device))
        seeker.eval()
    model = SkillVAE.load(args.skill, args.device).eval()
    H = model.horizon
    assert model.latent == "fsq" and cfg.prep_steps % H == 0 and cfg.n_hiders == 2
    shape = (cfg.prep_steps, cfg.prep_steps // H, cfg.n_hiders, H)
    pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED)
    M = args.maps
    starts = load_dir(args.starts, M)[0]
    assert len(starts["t"]) == M
    play = lambda rows, acts, seed: pl.play_many(  # noqa: E731
        cfg, pool, seeker, hider, starts, rows, acts, seed, args.device, args.batch)
    base = play(np.repeat(np.arange(M), REPS), None, 5).reshape(M, REPS).mean(1)
    chase = cfg.max_steps - cfg.prep_steps
    seen = lambda s: (chase - s) / (2 * chase) * 100  # noqa: E731
    lines = []
    ex = ProcessPoolExecutor(args.threads, mp_context=multiprocessing.get_context("spawn"))
    for mode in args.modes:
        t0 = time.time()
        rng, tie = np.random.default_rng(0), np.random.default_rng(1)  # 世代0はどの条件も同じ
        pop, total, plays = None, np.zeros(0), np.zeros(0, dtype=int)

        def grow(gen, k_make, k_keep, how, parents):
            """子を作り、これまでにない最終状態のものを地図ごとに k_keep 本まで足して1回遊ぶ。"""
            nonlocal pop, total, plays
            tidied = {}
            if parents is not None:
                ps = np.concatenate(parents)
                tidied = dict(zip(ps, tidy(ex, args.threads, args.run, starts, pop["cmap"][ps],
                                           pop["actions"][ps]), strict=True))
                print(f"  詰める: 親 {len(ps)} 本、1人あたり空いた後ろの歩 "
                      f"{np.mean([32 - np.max(np.flatnonzero(a[:, h]), initial=-1) - 1 for a in tidied.values() for h in (0, 1)]):.1f}"
                      f"（{time.time() - t0:.0f}秒）", flush=True)
            rows, forced, zin, u, uc, op, par = children(how, pop, parents, tidied, rng, M, k_make, shape)
            res = rollout(cfg, pool, model, starts, rows, forced, zin, u, uc, args.device, args.batch)
            res |= dict(cmap=rows, u=u, op=op, parents=par, gen=np.full(len(rows), gen))
            known = [set() for _ in range(M)]
            if pop is not None:
                for m, f in zip(pop["cmap"], pop["final"], strict=True):
                    known[m].add(f.tobytes())
            n_new, keep, dup = np.zeros(M, dtype=int), [], 0
            for i, m in enumerate(rows):
                key = res["final"][i].tobytes()
                if key in known[m]:
                    dup += 1
                elif n_new[m] < k_keep:
                    known[m].add(key)
                    n_new[m] += 1
                    keep.append(i)
            res = {k: v[keep] for k, v in res.items()}
            old = 0 if pop is None else len(pop["cmap"])
            pop = res if pop is None else {k: np.concatenate([pop[k], res[k]]) for k in res}
            total = np.concatenate([total, np.zeros(len(keep))])
            plays = np.concatenate([plays, np.zeros(len(keep), dtype=int)])
            add(np.arange(old, old + len(keep)), 1, 10 + gen)
            print(f"  {mode} 世代{gen}: {len(keep) / M:.1f}本/地図、重複 {dup / len(rows) * 100:.0f}%"
                  f"（{time.time() - t0:.0f}秒）", flush=True)

        def add(idx, reps, tag):
            nonlocal total, plays
            r = np.repeat(idx, reps)
            s = play(pop["cmap"][r], pop["actions"][r], tag)
            np.add.at(total, r, s)
            np.add.at(plays, r, 1)

        def top(idx_all, size, diverse=False):
            mean = total / np.maximum(plays, 1)
            keep = []
            for m in range(M):
                idx = idx_all[pop["cmap"][idx_all] == m]
                idx = idx[np.lexsort((tie.random(len(idx)), -mean[idx]))]
                if diverse:  # 区分が重ならないものを先に、足りなければ残りの上位で埋める
                    _, first = np.unique(pop["bucket"][idx], return_index=True)
                    head = np.sort(first)
                    idx = idx[np.concatenate([head, np.setdiff1d(np.arange(len(idx)), head)])]
                keep.append(idx[:size])
            return keep

        everyone = lambda: np.arange(len(total))  # noqa: E731
        grow(0, N0, N0, "fresh", None)
        for g in range(1, GENS + 1):
            cand = np.concatenate(top(everyone(), TOP_REFRESH))
            add(cand, REFRESH, 20 + g)
            grow(g, N_CHILD * OVERSAMPLE, N_CHILD, mode, top(cand, PARENTS, diverse=True))
        idx = everyone()
        for j, (size, reps) in enumerate(FINAL):
            idx = np.concatenate(top(idx, size))
            add(idx, reps, 30 + j)
        pick = np.concatenate(top(idx, 1))
        sel = (total / plays)[pick]
        fresh = play(np.repeat(pop["cmap"][pick], REPS), np.repeat(pop["actions"][pick], REPS, 0), 7)
        fresh = fresh.reshape(M, REPS).mean(1)
        np.savez_compressed(
            out / f"{mode}.npz", pick=pick, sel=sel, fresh=fresh, base=base,
            closed=pop["closed"][pick], sheltered=pop["sheltered"][pick], cmap=pop["cmap"][pick],
            total=total, plays=plays,
            **{f"pop_{k}": pop[k] for k in ("cmap", "zc", "actions", "bucket", "closed",
                                              "sheltered", "op", "gen", "parents")})
        diff = fresh - base
        shel = pop["sheltered"] == 2
        line = (f"{mode:<6} 候補 {len(total) / M:4.1f}/地図 対戦 {plays.sum() / M:5.1f}/地図 | "
                f"選んだときの得点 {sel.mean():+5.1f} | 遊び直し {fresh.mean():+5.1f}"
                f"（見られた割合 {seen(fresh.mean()):4.1f}%） | 方策だけ {base.mean():+5.1f} | "
                f"差 {diff.mean():+5.1f}±{diff.std(ddof=1) / np.sqrt(M):.1f}"
                f"（上回る地図 {(diff > 0).sum()}/{M}） | "
                f"選んだ手順: 2人とも囲まれた {(pop['closed'][pick] == 2).sum()}、"
                f"固定した箱で {(pop['sheltered'][pick] == 2).sum()}、"
                f"世代 {np.bincount(pop['gen'][pick], minlength=GENS + 1).tolist()}、"
                f"作り方 {np.bincount(pop['op'][pick], minlength=len(OPS)).tolist()} | "
                f"固定の閉じこもりの候補 {shel.sum()}本・{len(np.unique(pop['cmap'][shel]))}地図 | "
                f"{time.time() - t0:.0f}秒")
        print(line, flush=True)
        lines.append(line)
        for o in range(1, len(OPS)):
            j = np.flatnonzero(pop["op"] == o)
            if not len(j):
                continue
            box = lambda f: f[:, 2 * cfg.n_agents : 2 * cfg.n_agents + 2 * cfg.n_boxes].reshape(-1, cfg.n_boxes, 2)  # noqa: E731
            pr = pop["parents"][j]
            b0 = starts["box_pos"][pop["cmap"][j]]
            kept = tot = 0
            for c in {1: (0,), 2: (0, 1), 3: (0,), 4: (0,)}[o]:
                mv = (box(pop["final"][pr[:, c]]) != b0).any(-1)
                kept += ((box(pop["final"][j]) == box(pop["final"][pr[:, c]])).all(-1) & mv).sum()
                tot += mv.sum()
            was = (pop["sheltered"][pr] == 2).any(1)
            now = pop["sheltered"][j] == 2
            line = (f"    {OPS[o]:<6} {len(j)}本: 親が動かした箱が残る {kept / max(tot, 1):.2f}、"
                    f"閉じこもりの維持 {(was & now).sum()}/{was.sum()}、新しくできた {(~was & now).sum()}本")
            print(line, flush=True)
            lines.append(line)
        (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
