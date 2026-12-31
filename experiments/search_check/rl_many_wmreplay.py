"""選んだ手順を、世界モデルの中と本物の環境の両方で、新しい乱数で R 回ずつ遊び直す（世界モデルの中だけの伸びかを見る）。
RUN R NAME…  （rl/many/NAME の acts64・acts256 を使う）"""
import sys, time
import numpy as np
argv = sys.argv; run, reps, names = argv[1], int(argv[2]), argv[3:]
src = open("rl_many_cands.py", encoding="utf-8").read().split("t0 = time.time()")[0]  # 関数と設定だけを使う
sys.argv = ["x", run, "none", "/tmp/wmreplay_unused", "256", "256", "32"]; exec(src)  # noqa: S102


@torch.no_grad()
def replay(rows, plan):
    n = len(rows); state = pw.first_state(cfg, pool, st, rows, D); plan = torch.as_tensor(plan, device=D)
    ms, mh = seeker.initial_state(n * S, D), hider.initial_state(n * nh, D); grid, vec, _ = pw.observe(state, wm.visible(state), cfg)
    for t in range(T0):
        act, ms, mh = policies(grid, vec, ms, mh, n); act[:, S:] = plan[:, t]; state, grid, vec, _ = step(state, act)
    return chase(dict(state=state, ms=ms, mh=mh, grid=grid, vec=vec), np.arange(n))


t0, out = time.time(), {}; rows = np.repeat(np.arange(256), reps)
for n in names:
    P = [np.load(f) for f in sorted(Path("rl/many", n).glob("part*.npz"))]; ac = {N: np.concatenate([p[f"acts{N}"] for p in P]) for N in (64, 256)}
    for N, a in ac.items():
        torch.manual_seed(11); out[f"{n}_{N}_wm"] = replay(rows, np.repeat(a, reps, 0)).reshape(256, reps).mean(1)
        out[f"{n}_{N}_real"] = pl.play_many(cfg, pool, seeker, hider, st, rows, np.repeat(a, reps, 0), 12, D, 2048).reshape(256, reps).mean(1)
        print(n, N, f"世界モデル {out[f'{n}_{N}_wm'].mean():+.2f} 本物 {out[f'{n}_{N}_real'].mean():+.2f} {time.time() - t0:.0f}秒", flush=True)
np.savez("rl/many/wmreplay.npz", **out)
