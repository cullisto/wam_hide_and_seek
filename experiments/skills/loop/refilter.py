"""得点で選んだ過去のアーカイブ（it5s〜it7s）を、地図ごとに上位 K 本へ絞る。

picks の中の順番は score_select.diverse_top の順（得点の高い順で、区分が重ならないもの）なので、
地図ごとに先頭の K 本を取れば、--per-map K で選んだものと同じになる。
"""
import sys
from pathlib import Path

import numpy as np

from wam_hide_and_seek.skills import PrepEpisodes

K = int(sys.argv[1])
L = "output/skills/loop/"
for i in (5, 6, 7):
    p, e = np.load(f"{L}picks{i}.npz"), PrepEpisodes.load(f"{L}it{i}s.npz")
    m = p["map"]
    assert len(m) == len(e.source) and (np.diff(m) >= 0).all() and (np.diff(p["chunk"]) >= 0).all()
    # アーカイブの行の並びが picks と同じか：同じ地図の中では、始まりの箱の配置が同じになる
    box = np.concatenate([e.walls.reshape(len(m), -1), e.box_pos[:, 0].reshape(len(m), -1)], 1)
    first = np.searchsorted(m, m)
    assert (box == box[first]).all()
    # 同じ地図の中の順番も picks と同じか：探索のファイルの最後の箱の位置と比べる（20 ファイル分）
    files = sorted(Path(f"{L}search{i}").glob("chunk*.npz"))
    hit = [(np.load(files[c])["final_box_pos"][p["row"][p["chunk"] == c]].reshape(-1)
            == e.box_pos[p["chunk"] == c, -1].reshape(-1)).mean() for c in range(20)]
    print(i, "最後の箱の位置の一致", np.mean(hit).round(4))
    rank = np.arange(len(m)) - first
    keep = np.flatnonzero(rank < K)
    for g in np.unique(m)[:200]:
        s, b = p["score"][m == g][:K], p["bucket"][m == g][:K]
        assert (np.diff(s) <= 1e-9).all() and len(np.unique(b)) == len(b), g
    e.select(keep).save(f"{L}it{i}s_top{K}.npz")
    print(i, len(m), "->", len(keep), "得点", p["score"].mean().round(2), "->", p["score"][keep].mean().round(2))
