"""得点の散らばりを、手順の違いと追いかけっこの運に分ける（本物の環境、評価用の地図、1地図16本×8回）。
使い方: python rl_spread.py run OUT.npz ACTOR.pt|none RUN PART PARTS / python rl_spread.py report NAME=GLOB …"""
import sys
import numpy as np
argv, sys.argv = sys.argv, ["x"]
K, P = 16, 8
if argv[1] == "run":
    import torch, pipeline as pl, planner_wm as pw, code_rl as cr
    out, act, run, part, parts = argv[2], argv[3], argv[4], int(argv[5]), int(argv[6])
    torch.set_num_threads(1); D = "cuda"
    cfg, sk, hd = pl.load(run, D); pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED)
    st = pw.load_dir("branch/loop8s", 256)[0]; vae = pw.SkillVAE.load("loop8s.pt", D).eval()
    if act != "none":
        a = cr.Actor(vae).to(D).eval(); a.load_state_dict(torch.load(act, map_location=D, weights_only=True)["actor"]); vae.prior = a.forward
    rows = np.repeat(np.arange(96)[part::parts], K); r = np.random.default_rng(50 + part)
    ac, fin = pw.propose(cfg, pool, None, "real", vae, st, rows, r.random((len(rows), 32, 2)), r.random((len(rows), 4, 2)), D, 2048)
    rep = np.tile(np.arange(len(rows)), P)
    s = pl.play_many(cfg, pool, sk, hd, st, rows[rep], ac[rep], 900 + part, D, 2048).reshape(P, -1, K).transpose(1, 2, 0)
    np.savez(out, s=s, fin=fin.reshape(len(s), K, -1))
else:
    import glob
    for a in argv[2:]:
        n, g = a.split("="); d = [np.load(f) for f in sorted(glob.glob(g))]
        s = np.concatenate([x["s"] for x in d]); f = np.concatenate([x["fin"] for x in d])
        noise = s.var(2, ddof=1).mean(); plan = s.mean(2).var(1, ddof=1).mean() - noise / P
        best = s[:, :, ::2].mean(2).argmax(1); ev = s[:, :, 1::2].mean(2)
        gain = ev[np.arange(len(s)), best] - ev.mean(1)
        print(f"{n}: {len(s)}地図 平均 {s.mean():+.1f} | 1試合ずつの散らばり {(noise + plan)**.5:.1f} = 運 {noise**.5:.1f} と 手順の違い {max(plan, 0)**.5:.1f} "
              f"（分散の {plan / (plan + noise) * 100:.0f}%が手順） | 16本のうち最後の盤面が違うもの {np.mean([len(np.unique(x, axis=0)) for x in f]):.1f} | "
              f"16本から得点で選ぶ得 {gain.mean():+.1f}±{gain.std(ddof=1) / len(s)**.5:.1f} → {ev[np.arange(len(s)), best].mean():+.1f}")
