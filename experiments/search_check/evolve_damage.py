"""差し替え・組み合わせで、親の手順がどれだけ残るかを測る（evolve_eval.py の出力から）。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as pl  # noqa: E402
import planner_eval as pe  # noqa: E402

cfg, _, _ = pl.load(pe.RUN, "cpu")
pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED)
st = pe.load_dir("output/search_check/branch/loop8s", 256)[0]
for name in ("mut", "cross"):
    z = np.load(f"output/search_check/peval/evo8/{name}.npz")
    cm, A, C = z["pop_cmap"], z["pop_actions"], z["pop_codes"]
    n = len(cm)
    env = pl.env_from(cfg, pool, pl.take(st, cm), 0)
    env._observe = lambda n=n: ({}, np.zeros((n, 4, 4), bool))
    b0 = env.state.box_pos.copy()
    for t in range(32):
        f = np.zeros((n, 4), int)
        f[:, 2:] = A[:, t]
        env.step(f)
    pos, box, lock = env.state.pos[:, 2:].astype(int), env.state.box_pos.copy(), env.state.box_locked.copy()
    moved = (box != b0).any(-1)
    op, par, sh = z["pop_op"], z["pop_parents"], z["pop_sheltered"]
    rng = np.random.default_rng(0)
    for o, lab in ((1, "差し替え"), (2, "組み合わせ")):
        k = np.flatnonzero(op == o)
        if not len(k):
            continue
        p, q = par[k, 0], par[k, 1]
        ref = np.stack([p, q], 1)  # 1人目は親1、2人目は親2（差し替えでは同じ親）
        d = np.stack([np.abs(pos[k, h] - pos[ref[:, h], h]).sum(-1) for h in (0, 1)], 1)
        same = np.stack([(A[k, :, h] == A[ref[:, h], :, h]).reshape(len(k), 4, 8).mean(2) for h in (0, 1)], 2)
        ch = np.stack([C[k, :, h] != C[ref[:, h], :, h] for h in (0, 1)], 2)
        u = same < 1  # 行動が変わった区間
        # 無作為な別候補（同じ地図の世代0）との距離を、壊れきった場合の目安にする
        g0 = np.array([rng.choice(np.flatnonzero((cm == m) & (z["pop_gen"] == 0))) for m in cm[k[:2000]]])
        dr = np.abs(pos[g0] - pos[ref[:2000, 0]]).sum(-1)
        print(f"{name} {lab} n={len(k)}: 行動の一致 {same.mean():.2f}、変わった区間の数 {u.sum((1, 2)).mean():.1f}/8（符号が変わった {ch.sum((1, 2)).mean():.1f}）")
        print(f"  最後の位置のずれ/人 平均 {d.mean():.1f}マス、0マス {np.mean(d == 0):.2f}（無作為な別候補: {dr.mean():.1f}マス、{np.mean(dr == 0):.2f}）")
        # 親が動かした箱が、同じ場所に残るか
        P = np.unique(np.concatenate([p, q]))
        num = den = lk = lden = 0
        for s_ in {0: [p], 1: [p, q]}[int(o == 2)]:
            m_ = moved[s_]
            num += ((box[k] == box[s_]).all(-1) & m_).sum(); den += m_.sum()  # noqa
            l_ = lock[s_] & m_
            lk += ((box[k] == box[s_]).all(-1) & lock[k] & l_).sum(); lden += l_.sum()  # noqa
        print(f"  親が動かした箱が同じ場所にある {num / max(den, 1):.2f}、動かして固定した箱が残る {lk / max(lden, 1):.2f}（{lden}個）")
        for lab2, s_ in (("親1", p),) + ((("親2", q),) if o == 2 else ()):
            w = sh[s_] == 2
            print(f"  {lab2}が固定の閉じこもり {w.sum()}本 → 子も閉じこもり {(sh[k][w] == 2).sum()}本")
        w = (sh[p] < 2) & (sh[q] < 2)
        print(f"  親がどれも閉じこもりでない {w.sum()}本 → 子が閉じこもり {(sh[k][w] == 2).sum()}本")
        if o == 1:
            first = np.argmax(u.any(2), 1)
            nz = u.any((1, 2))
            for c in range(4):
                w = nz & (first == c)
                keep = (sh[p[w]] == 2)
                ms = [((box[k[w]] == box[p[w]]).all(-1) & moved[p[w]]).sum() / max(moved[p[w]].sum(), 1)]
                print(f"    最初に変わる区間 {c + 1}: {w.sum()}本、位置のずれ {d[w].mean():.1f}、箱が残る {ms[0]:.2f}、閉じこもりの維持 {(sh[k[w]][keep] == 2).sum()}/{keep.sum()}")
