"""候補を増やした測定（rl/many）を、同じ地図どうしで比べる。 python rl_many_compare.py NEW BASE [OTHER …]"""
import sys
from math import comb
from pathlib import Path
import numpy as np
R = Path("output/search_check/peval/rl/many"); names = sys.argv[1:]; G = {}
se = lambda x: x.std(ddof=1) / len(x) ** 0.5  # noqa: E731
sign = lambda w, l: min(1.0, 2 * sum(comb(w + l, i) for i in range(min(w, l) + 1)) / 2 ** (w + l)) if w + l else 1.0  # noqa: E731
for n in names:
    P = [np.load(f) for f in sorted((R / n).glob("part*.npz"))]; c = lambda k: np.concatenate([p[k] for p in P])  # noqa: E731,B023
    F = np.load(R / n / "final.npz"); sh, cl, fi = c("shel") == 2, c("closed") == 2, c("first").astype(float); m = np.arange(len(sh)); K = [N for N in (64, 256, 1024) if N <= sh.shape[1]]
    G[n] = {N: dict(f=F[f"fresh{N}"], has=sh[:, :N].any(1), cnt=sh[:, :N].sum(1), sel=sh[m, c(f"pick{N}")]) for N in K}
    print(f"== {n}  候補の平均 {fi[:, :256].mean():+.2f}  同じ地図の候補の1試合の散らばり {fi[:, :256].std(1).mean():.1f}")
    for N in K:
        g = G[n][N]; print(f"  {N:4d}本 {g['f'].mean():+.2f}±{se(g['f']):.2f} 見つかる {(48 - g['f'].mean()) / .96:.1f}% | 固定の候補 {g['cnt'].sum()}本・{g['has'].sum()}地図（上位 {np.sort(g['cnt'])[::-1][:5].tolist()}） 選ばれた {g['sel'].sum()} | 囲まれた候補 {cl[:, :N].sum()}本・{cl[:, :N].any(1).sum()}地図 選ばれた {cl[m, c(f'pick{N}')].sum()}")
for b in names[1:]:
    for N in G[names[0]].keys() & G[b].keys():
        x, y = G[names[0]][N], G[b][N]; d = x["f"] - y["f"]; w = lambda k: (int((x[k] & ~y[k]).sum()), int((y[k] & ~x[k]).sum()))  # noqa: E731,B023
        print(f"{names[0]} − {b} {N}本: {d.mean():+.2f}±{se(d):.2f} | 固定の候補がある地図 だけ {w('has')} p={sign(*w('has')):.2f} | 選ばれた地図 だけ {w('sel')} p={sign(*w('sel')):.2f}")
