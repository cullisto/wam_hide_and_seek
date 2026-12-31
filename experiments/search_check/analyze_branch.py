import sys
from pathlib import Path
import numpy as np
import os
K = int(os.environ.get("K", 64))
print("方法       | 新しく2人とも囲まれた本数 | 割合    | そうなった地図 | 違う最終状態の数 | うち固定あり | 1人以上が新しく囲まれた")
for d in sys.argv[1:]:
    z = [np.load(f) for f in sorted(Path(d).glob("chunk*.npz"))]
    c0 = np.concatenate([a["closed0"] for a in z]); c = np.concatenate([a["closed"] for a in z])
    s = np.concatenate([a["sheltered"] for a in z]); h = np.concatenate([a["state_hash"] for a in z])
    maps = len(c) // K
    ok = np.repeat(c0.reshape(maps, K)[:, 0] < 2, K)  # 開始時に2人とも囲まれていた地図は除く
    new = (c == 2) & ok
    uniq = len(set(zip(np.arange(len(c))[new] // K, h[new])))
    uniq_s = len(set(zip(np.arange(len(c))[new & (s == 2)] // K, h[new & (s == 2)])))
    print(f"{Path(d).name:<10} | {new.sum():6d} | {new.sum() / ok.sum() * 100:.3f}% | "
          f"{new.reshape(maps, K).any(1).sum():4d} / {ok.reshape(maps, K)[:, 0].sum()} | "
          f"{uniq:5d} | {uniq_s:4d} | {((c > c0) & ok).mean() * 100:.2f}%")
