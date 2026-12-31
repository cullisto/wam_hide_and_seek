"""真似た方策（view / full）が、同じ地図の候補の良し悪しを見分けているか。

候補の集まり（評価用の地図、1地図 K 本ずつ）: vae = VAE から引いた手順、full / view = 真似た方策自身から引いた手順。
それぞれの候補に、2つの方策が付ける対数尤度と、PLAYS 回の対戦の得点（1回ずつ保存）を求める。
使い方: python il_rank.py run OUT_DIR PART PARTS [--maps 256] [--cands 32] [--plays 8] …
        python il_rank.py report OUT_DIR
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["run", "report"])
ap.add_argument("out")
ap.add_argument("part", type=int, nargs="?", default=0)
ap.add_argument("parts", type=int, nargs="?", default=1)
ap.add_argument("--maps", type=int, default=256)
ap.add_argument("--cands", type=int, default=32)
ap.add_argument("--plays", type=int, default=8)
ap.add_argument("--device", default="cuda")
ap.add_argument("--batch", type=int, default=2048)
ap.add_argument("--run")
SETS = ("vae", "full", "view")


@torch.no_grad()
def run(a):
    sys.argv = ["x"]
    import il_check as il
    import pipeline as pl
    import planner_wm as pw

    torch.set_num_threads(1)
    dev, t0 = a.device, time.time()
    cfg, seeker, hider = pl.load(a.run, dev)
    pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED)
    starts = pw.load_dir("branch/loop8s", 256)[0]
    table = il.build_ray_table(cfg.view_radius, cfg.view_angle)
    maps = np.arange(a.maps)[a.part :: a.parts]
    rows, S, T, nh = np.repeat(maps, a.cands), cfg.n_seekers, cfg.prep_steps, cfg.n_hiders
    nets = {}
    for m in ("view", "full"):
        ck = torch.load(f"il/{m}.pt", map_location=dev, weights_only=True)
        nets[m] = il.make_net(cfg).to(dev).eval()
        nets[m].load_state_dict(ck["model"])

    def loglik(acts):
        res = {m: [] for m in nets}
        for i in range(0, len(rows), a.batch):
            r, ac = rows[i : i + a.batch], torch.as_tensor(acts[i : i + a.batch])
            game, st = pw.RealGame(cfg, pool, starts, r), pw.first_state(cfg, pool, starts, r, dev)
            mem = {m: nets[m].initial_state(len(r) * nh, dev) for m in nets}
            tot = {m: np.zeros((len(r), T)) for m in nets}
            for t in range(T):
                seen = il.exact_view(st, cfg, table)
                for m, net in nets.items():
                    g, v = il.inputs(st, cfg, m, seen if m == "view" else None)
                    lo, _, mem[m] = net(g.flatten(0, 1)[None], v.flatten(0, 1)[None], mem[m])
                    lp = lo[0].log_softmax(-1).view(len(r), nh, -1).gather(-1, ac[:, t, :, None].to(dev))
                    tot[m][:, t] = lp.sum((1, 2)).cpu().numpy()
                full = torch.zeros(len(r), cfg.n_agents, dtype=torch.long)
                full[:, S:] = ac[:, t]
                st = game.step(st, full)
            for m in nets:
                res[m].append(tot[m])
        return {m: np.concatenate(x) for m, x in res.items()}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save = {"maps": maps}
    for si, name in enumerate(SETS):
        if name == "vae":
            vae = pw.SkillVAE.load("loop8s.pt", dev).eval()
            rng = np.random.default_rng(500 + a.part)
            acts = pw.propose(cfg, pool, None, "real", vae, starts, rows, rng.random((len(rows), T, nh)),
                              rng.random((len(rows), T // vae.horizon, nh)), dev, a.batch)[0]
        else:
            acts = il.rollout(cfg, pool, starts, rows, nets[name], name, 1.0, 600 + a.part, dev, a.batch, table)
        t1 = time.time()
        for m, x in loglik(acts).items():
            save[f"{name}_ll_{m}"] = x.reshape(len(maps), a.cands, T)
        t2 = time.time()
        rep = np.tile(np.arange(len(rows)), a.plays)
        sc = pl.play_many(cfg, pool, seeker, hider, starts, rows[rep], acts[rep], 700 + 10 * a.part + si, dev, a.batch)
        save[f"{name}_score"] = sc.reshape(a.plays, len(maps), a.cands).transpose(1, 2, 0)
        save[f"{name}_acts"] = acts.reshape(len(maps), a.cands, T, nh).astype(np.int8)
        print(f"{a.part} {name} 尤度 {t2 - t1:.0f}秒 対戦 {time.time() - t2:.0f}秒 計 {time.time() - t0:.0f}秒", flush=True)
        np.savez_compressed(out / f"part{a.part}.npz", **save)
    (out / f"part{a.part}.done").touch()


def report(a):
    ds = [np.load(f) for f in sorted(Path(a.out).glob("part*.npz"))]
    get = lambda k: np.concatenate([d[k] for d in ds])  # noqa: E731
    dm = lambda x: x - x.mean(1, keepdims=True)  # noqa: E731
    rng = np.random.default_rng(0)
    M = len(get("maps"))
    boot = [rng.integers(0, M, M) for _ in range(1000)]

    def corr(x, y):  # 地図ごとの平均を引いた相関と、地図の引き直しによる誤差
        sxy, sxx, syy = (x * y).sum(1), (x * x).sum(1), (y * y).sum(1)
        f = lambda i: sxy[i].sum() / np.sqrt(sxx[i].sum() * syy[i].sum())  # noqa: E731
        return f(slice(None)), np.std([f(b) for b in boot])

    for name in SETS:
        sc, acts = get(f"{name}_score"), get(f"{name}_acts")
        P = sc.shape[2]
        y = dm(sc.mean(2))
        r_half = corr(dm(sc[:, :, ::2].mean(2)), dm(sc[:, :, 1::2].mean(2)))[0]
        rel = 2 * r_half / (1 + r_half)  # P 回の平均の信頼性
        print(f"\n■ 候補: {name}（{M}地図×{sc.shape[1]}本×{P}回） 平均 {sc.mean():+.1f} 得点の信頼性 {rel:.2f}"
              f"（完全に見分けたときの相関の上限 {rel**.5:.2f}）")
        # 半分の対戦で選び、残り半分で測る（選ぶときの運を除く）
        best = sc[:, :, ::2].mean(2).argmax(1)
        ev = sc[:, :, 1::2].mean(2)
        se = lambda v: f"{v.mean():+.1f}±{v.std(ddof=1) / M**.5:.1f}"  # noqa: E731
        print(f"  選び方と得点の、候補の平均との差: 得点で選ぶ {se(dm(ev)[np.arange(M), best])}", end="")
        for m in ("full", "view"):
            print(f" / {m} の尤度で選ぶ {se(y[np.arange(M), get(f'{name}_ll_{m}').sum(2).argmax(1)])}", end="")
        print()
        feat = np.stack([dm((acts == k).sum((2, 3)).astype(float)) for k in (0, 5, 6)]
                        + [dm((acts[:, :, 16:] == 0).sum((2, 3)).astype(float))], -1)
        res = lambda v: v - (feat @ np.linalg.lstsq(feat.reshape(-1, 4), v.ravel(), rcond=None)[0])  # noqa: E731
        for m in ("full", "view"):
            ll = get(f"{name}_ll_{m}")
            c, e = corr(dm(ll.sum(2)), y)
            c2, e2 = corr(res(dm(ll.sum(2))), res(y))
            c3 = [corr(dm(ll[:, :, k : k + 8].sum(2)), y)[0] for k in (0, 8, 16, 24)]
            print(f"  {m:<4} の尤度と得点の相関 {c:+.3f}±{e:.3f}（上限に対して {c / rel**.5:+.2f}） 行動の種類の数をそろえると "
                  f"{c2:+.3f}±{e2:.3f} 8歩ごと {' '.join(f'{v:+.2f}' for v in c3)}")
        for lab, f in (("STAY の数", feat[..., 0]), ("GRAB の数", feat[..., 1]), ("LOCK の数", feat[..., 2])):
            print(f"  参考 {lab} と得点 {corr(f, y)[0]:+.3f}", end="")
        print()


if __name__ == "__main__":
    a = ap.parse_args()
    (run if a.cmd == "run" else report)(a)
