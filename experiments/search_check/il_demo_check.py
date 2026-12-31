"""手本の地図の上で、方策だけ・手本そのもの・真似た方策を比べる（it8s、学習に使った地図と、検証に残した地図）。"""
import sys
import numpy as np, torch
args_ = sys.argv[1:]; sys.argv = ["x"]
import il_check as il, pipeline as pl, planner_wm as pw
run, which = args_[0], args_[1]
torch.set_num_threads(2)
D = "cuda"; cfg, sk, hd = pl.load(run, D); pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED)
table = il.build_ray_table(cfg.view_radius, cfg.view_angle)
d = np.load("il/demos/it8s.npz")
held = np.isin(np.arange(4096), np.random.default_rng(0).permutation(4096)[:409])[3072:]  # it8s は4つ目のファイル
va = np.flatnonzero(held)[:96]; tr = np.flatnonzero(~held)[:160]
m = np.concatenate([tr, va]); REP = 12
starts = {}
like = pw.load_dir("branch/loop8s", 4)[0]
for f in pl.FIELDS:
    v = d[f][m * 4] if f in ("walls", "box_shape") else np.zeros(len(m)) if f in ("t", "map_idx") else d[f][m * 4, 0]
    starts[f] = np.asarray(v).astype(like[f].dtype)
rows = np.repeat(np.arange(len(m)), REP)
if which == "base": acts = None
elif which == "demo": acts = d["actions"][m[rows] * 4 + np.tile(np.arange(REP) % 4, len(m))][:, :, 2:].astype(np.int64)
else:
    ck = torch.load(f"il/{which}.pt", map_location=D, weights_only=True); net = il.make_net(cfg).to(D).eval(); net.load_state_dict(ck["model"])
    acts = il.rollout(cfg, pool, starts, rows, net, ck["mode"], 1.0, 3, D, 2048, table)
s = pl.play_many(cfg, pool, sk, hd, starts, rows, acts, 7, D, 2048).reshape(len(m), REP)
f = lambda x: f"{x.mean():+.1f}±{x.mean(1).std(ddof=1) / len(x)**.5:.1f}"
print(f"{which:<5} 学習に使った地図 {f(s[:len(tr)])}  検証の地図 {f(s[len(tr):])}", [f"{s[:, i::4].mean():+.1f}" for i in range(4)] if which == "demo" else "")
