"""位置の復元を足した VAE（pos）と足さない VAE（base）の比較。同じ地図どうし。 python vaepos_compare.py"""
from math import comb
from pathlib import Path
import numpy as np
O, N = Path("output/search_check"), ("loop8s", "base_s0", "base_s1", "pos_s0", "pos_s1")
sign = lambda w, l: min(1.0, 2 * sum(comb(w + l, i) for i in range(min(w, l) + 1)) / 2 ** (w + l)) if w + l else 1.0  # noqa: E731
cnt = {}
print("候補256本 × 評価用の地図（新しく2人とも囲まれた。開始時に囲まれていた地図は除く）")
for n in N:
    z = [np.load(f) for f in sorted((O / f"branch/c256_{n}").glob("chunk*.npz"))]
    if len(z) < 32: print(n, "未完了", len(z)); continue
    g = lambda k: np.concatenate([a[k] for a in z]).reshape(-1, 256)  # noqa: E731
    ok = g("closed0")[:, 0] < 2; c, s, h = (g(k)[ok] for k in ("closed", "sheltered", "state_hash"))
    cnt[n] = {"囲まれた": (c == 2).sum(1), "固定した箱で": (s == 2).sum(1)}
    print(f"{n:8s} " + "  ".join(f"{k} {v.sum():4d}本（{v.mean() / 2.56:.3f}%）{(v > 0).sum():3d}/{ok.sum()}地図" for k, v in cnt[n].items())
          + f"  違う最終状態 {np.mean([len(set(r)) for r in h]):.0f}/256")
for k in ("囲まれた", "固定した箱で"):
    for a, b in (("pos_s0", "base_s0"), ("pos_s1", "base_s1"), ("pos_s0", "pos_s1"), ("base_s0", "base_s1")):
        if a in cnt and b in cnt:
            x, y = cnt[a][k] > 0, cnt[b][k] > 0; w, l = int((x & ~y).sum()), int((y & ~x).sum()); print(f"  {k}: {a} だけ {w} 地図、{b} だけ {l} 地図（p={sign(w, l):.3f}）")
    if all(n in cnt for n in N):  # 地図ごとに2つの乱数を平均した差。誤差は地図の抜き直し
        d = sum(cnt[n][k] * (1 if n[0] == "p" else -1) for n in N[1:]) / 2 / 2.56; b = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
        print(f"  {k}: 割合の差 pos − base {d.mean():+.3f}%（95%の範囲 {np.quantile(b, 0.025):+.3f} 〜 {np.quantile(b, 0.975):+.3f}）")
F = {n: O / "peval/rl/many" / ("pre" if n == "loop8s" else n) / "final.npz" for n in N}; F = {n: np.load(f) for n, f in F.items() if f.exists()}
print("本物の環境で遊び直した得点（256地図）")
for n, f in F.items(): print(f"{n:8s} " + "  ".join(f"{K}本から {f[f'fresh{K}'].mean():+.1f}（見つかる割合 {(48 - f[f'fresh{K}'].mean()) / 0.96:.1f}%）" for K in (64, 256)))
for K in (64, 256):
    for a, b in (("pos_s0", "base_s0"), ("pos_s1", "base_s1"), ("base_s0", "loop8s"), ("base_s1", "loop8s")):
        if a in F and b in F: d = F[a][f"fresh{K}"] - F[b][f"fresh{K}"]; print(f"  {K}本: {a} − {b} {d.mean():+.1f}±{d.std(ddof=1) / 16:.1f}")
    if all(n in F for n in N[1:]):
        d = sum(F[n][f"fresh{K}"] * (1 if n[0] == "p" else -1) for n in N[1:]) / 2; print(f"  {K}本: pos − base（2つの平均） {d.mean():+.1f}±{d.std(ddof=1) / 16:.1f}")
