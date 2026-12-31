"""得点を手がかりに準備の手順を改良する探索（進化的な探索）を、隠れる側として評価する。

手順 = 隠れる側2人 × 4区間の符号（skill VAE）と、復号器が行動を引くときに使う乱数。
乱数も手順の一部として持つので、何も変えなければ同じ行動になり、変えた区間のあとも、
盤面が変わらない限り同じ行動を続ける（盤面が変われば、復号器がそれに合わせて動く）。

地図ごとに、候補は全部で 64 本、鬼との対戦は全部で 192 回（planner_eval.py と同じ）:
  世代0: VAE の事前分布から 24 本 → 1回ずつ
  世代1・2: 上位8本に +2 回 → 上位4本を親にする（2人の位置の区分が重ならないものを優先）
            → 親から 20 本作る → 1回ずつ
  最後: 上位8本に +4 回 → 上位4本に +16 回 → 1本選ぶ → 新しい乱数で21回遊び直す
子の作り方（--modes）:
  fresh : 親を使わず、VAE から新しく引く（対照。対戦の配り方だけが planner_eval と違う）
  mut   : 差し替え。親の8個の符号のうち1〜2個を、その時点の盤面で事前分布から引き直す
  cross : 半分は差し替え、半分は組み合わせ（1人目は親1、2人目は親2の手順）
選ぶことには得点と位置の区分だけを使い、箱や閉じこもりは記録するだけ。

使い方: python evolve_eval.py OUT --skill skill_vae.pt --starts branch/loop8s [--modes fresh mut cross]
"""

import argparse
import sys
import time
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


@torch.no_grad()
def rollout(cfg, pool, model, starts, rows, codes, u, uc, device, batch):
    """準備の32歩を動かす。codes が -1 の区間は、その時点の盤面で事前分布から引く（乱数は uc）。"""
    keys = ("codes", "actions", "final", "bucket", "closed", "sheltered")
    out = {k: [] for k in keys}
    H, S = model.horizon, cfg.n_seekers
    for i in range(0, len(rows), batch):
        r = rows[i : i + batch]
        n, nh = len(r), cfg.n_hiders
        env = pl.env_from(cfg, pool, pl.take(starts, r), 0)
        a = env.n_agents
        env._observe = lambda n=n, a=a: ({}, np.zeros((n, a, a), dtype=bool))
        code = codes[i : i + batch].copy()
        ut = torch.as_tensor(u[i : i + batch], device=device)
        uct = torch.as_tensor(uc[i : i + batch], device=device)
        acts = np.zeros((n, cfg.prep_steps, nh), dtype=np.int64)
        for t in range(cfg.prep_steps):
            views = [render_env(env, torch.full((n,), j, device=device)) for j in range(S, a)]
            grid, vec = (torch.stack(x, 1).flatten(0, 1) for x in zip(*views, strict=True))
            c = t // H
            if t % H == 0:
                new = draw(model.prior(grid, vec), uct[:, c].flatten()).view(n, nh).cpu().numpy()
                code[:, c] = np.where(code[:, c] < 0, new, code[:, c])
                z = model.code_vector(torch.as_tensor(code[:, c].reshape(-1), device=device)).to(grid)
            act = draw(model.decode(grid, vec, z), ut[:, t].flatten()).view(n, nh).cpu().numpy()
            acts[:, t] = act
            full = np.zeros((n, a), dtype=np.int64)
            full[:, ~env.is_seeker] = act
            env.step(full)
        s = env.state
        cell = s.pos[:, ~env.is_seeker].astype(np.int64) // 4
        cell = np.sort(cell[..., 0] * 4 + cell[..., 1], axis=1)
        out["codes"].append(code)
        out["actions"].append(acts)
        out["final"].append(np.concatenate(
            [s.pos.reshape(n, -1), s.box_pos.reshape(n, -1), s.box_locked], 1).astype(np.int8))
        out["bucket"].append(cell[:, 0] * 16 + cell[:, 1])
        out["closed"].append(cut_off(env, only_locked=False))
        out["sheltered"].append(cut_off(env, only_locked=True))
    return {k: np.concatenate(v) for k, v in out.items()}


def children(mode, pop, parents, rng, n_maps, k, shape):
    """地図ごとに k 本の子の (地図, codes, u, uc, 作り方, 親) を作る。作り方: 0 新規 1 差し替え 2 組み合わせ。"""
    n = n_maps * k
    prep, chunks, nh, H = shape
    rows = np.repeat(np.arange(n_maps), k)
    codes = np.full((n, chunks, nh), -1)
    u, uc = rng.random((n, prep, nh)), rng.random((n, chunks, nh))
    op, par = np.zeros(n, dtype=int), np.full((n, 2), -1)
    if mode == "fresh":
        return rows, codes, u, uc, op, par
    for i in range(n):
        ps = parents[rows[i]]
        cross = mode == "cross" and i % 2 == 1 and len(ps) > 1
        if cross:
            p, q = rng.choice(ps, 2, replace=False)
            codes[i, :, 0], codes[i, :, 1] = pop["codes"][p][:, 0], pop["codes"][q][:, 1]
            u[i, :, 0], u[i, :, 1] = pop["u"][p][:, 0], pop["u"][q][:, 1]
            op[i], par[i] = 2, (p, q)
            continue
        p = rng.choice(ps)
        new_u = u[i].copy()
        codes[i], u[i] = pop["codes"][p], pop["u"][p]
        for g in rng.choice(chunks * nh, rng.integers(1, 3), replace=False):
            c, h = divmod(g, nh)
            codes[i, c, h] = -1
            u[i, c * H : (c + 1) * H, h] = new_u[c * H : (c + 1) * H, h]
        op[i], par[i] = 1, (p, p)
    return rows, codes, u, uc, op, par


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--skill", required=True)
    p.add_argument("--starts", required=True, help="開始状態を取る branch_check の出力")
    p.add_argument("--modes", nargs="+", default=["fresh", "mut", "cross"])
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
    for mode in args.modes:
        t0 = time.time()
        rng, tie = np.random.default_rng(0), np.random.default_rng(1)  # 世代0はどの条件も同じ
        pop, total, plays = None, np.zeros(0), np.zeros(0, dtype=int)

        def grow(gen, k_make, k_keep, how, parents):
            """子を作り、これまでにない最終状態のものを地図ごとに k_keep 本まで足して1回遊ぶ。"""
            nonlocal pop, total, plays
            rows, codes, u, uc, op, par = children(how, pop, parents, rng, M, k_make, shape)
            res = rollout(cfg, pool, model, starts, rows, codes, u, uc, args.device, args.batch)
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
            **{f"pop_{k}": pop[k] for k in ("cmap", "codes", "actions", "bucket", "closed",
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
                f"作り方 {np.bincount(pop['op'][pick], minlength=3).tolist()} | "
                f"固定の閉じこもりの候補 {shel.sum()}本・{len(np.unique(pop['cmap'][shel]))}地図 | "
                f"{time.time() - t0:.0f}秒")
        print(line, flush=True)
        lines.append(line)
        (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
