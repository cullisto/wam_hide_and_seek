"""rl_many_cands.py の結果: 候補の数ごとの得点（本物の環境で遊び直し）と、閉じこもり。"""
import sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); R = {}
se = lambda x: x.std(ddof=1) / len(x) ** 0.5  # noqa: E731
for name in ("pre", "x4"):
    fs = sorted((D / name).glob("part*.npz")); P = [np.load(f) for f in fs]; cat = lambda k: np.concatenate([p[k] for p in P])  # noqa: E731,B023
    fin = np.load(D / name / "final.npz"); shel, closed, first = cat("shel"), cat("closed"), cat("first"); m = np.arange(len(shel)); R[name] = {}
    print(f"== {name}: {len(m)}地図 × {shel.shape[1]}本、区切り {len(fs)}、箱の一致 {np.mean([p['agree'] for p in P]):.4f}、1本の平均 {first.mean():.2f}")
    print(f"   全候補のうち 固定で2人とも {(shel == 2).sum()}本（{(shel == 2).mean():.5%}）、囲まれた {(closed == 2).sum()}本（{(closed == 2).mean():.5%}）")
    for N in (64, 256, 1024):
        f, p = fin[f"fresh{N}"], cat(f"pick{N}"); s, c = shel[m, p] == 2, closed[m, p] == 2
        R[name][N] = dict(f=f, s=s, c=c, has=(shel[:, :N] == 2).any(1))
        print(f"   {N:>4}本: 得点 {f.mean():+.2f}±{se(f):.2f} 見つかる割合 {(48 - f.mean()) / .96:.1f}% 選んだときの得点 {cat(f'sel{N}').mean():+.1f} | 固定で2人とも: 候補あり {R[name][N]['has'].sum()} 選ばれた {s.sum()} | 囲まれた: 候補あり {(closed[:, :N] == 2).any(1).sum()} 選ばれた {c.sum()}"
              + (f" | 固定を選んだ地図の得点 {f[s].mean():+.1f}、その地図で64本のとき {R[name][64]['f'][s].mean():+.1f}" if s.any() else ""))
    for a, b in ((256, 64), (1024, 256), (1024, 64)):
        x = R[name][a]["f"] - R[name][b]["f"]; print(f"   {a}−{b}: {x.mean():+.2f}±{se(x):.2f}（{(x > 0).sum()}勝{(x < 0).sum()}敗）")
print("== 4倍版 − 学習前（同じ地図）")
for N in (64, 256, 1024):
    x = R["x4"][N]["f"] - R["pre"][N]["f"]; a, b = R["x4"][N]["s"], R["pre"][N]["s"]
    print(f"   {N:>4}本: {x.mean():+.2f}±{se(x):.2f} | 固定で閉じこもりを選んだ地図 4倍版だけ {(a & ~b).sum()} 学習前だけ {(b & ~a).sum()} 両方 {(a & b).sum()} | 地図番号 4倍版 {np.flatnonzero(a).tolist()}")
