"""改良する探索の親と子を並べた動画を作る（evolve_eval.py の出力。鬼は seeker2）。

  mut_random  : 差し替えの親子を無作為に3組（最初に変わる区間が1・2・3以降から1組ずつ）
  mut_shelter : 差し替えで、閉じこもりが壊れた・残った・新しくできた、の3組（それぞれ無作為）
  cross       : 組み合わせ。上段は無作為、下段は新しく閉じこもりができたもの（親1・親2・子）
隠れる側に 1・2 の番号を付ける。使い方: python record_family.py OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as pl  # noqa: E402
import planner_eval as pe  # noqa: E402
import record_cands as rc  # noqa: E402

small = ImageFont.truetype("C:/Windows/Fonts/meiryob.ttc", 12)
plain = rc.render_frame


def numbered(walls, pos, *a, **k):
    im = Image.fromarray(plain(walls, pos, *a, **k))
    d = ImageDraw.Draw(im)
    for j in (2, 3):
        y, x = pos[j]
        d.text(((x + 0.5) * rc.CELL, (y + 0.5) * rc.CELL), str(j - 1), fill="white", font=small, anchor="mm",
               stroke_width=1, stroke_fill="black")
    return np.asarray(im)


rc.render_frame = numbered


def main():
    out = Path(sys.argv[1])
    cfg, seeker, hider = pl.load(pe.RUN, "cpu")
    seeker.load_state_dict(torch.load("output/search_check/peval/seeker2_0244.pt", map_location="cpu"))
    pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED)
    st = pe.load_dir("output/search_check/branch/loop8s", 256)[0]
    rng = np.random.default_rng(0)
    load = lambda n: np.load(f"output/search_check/peval/evo8/{n}.npz")  # noqa: E731

    def genes(z, i, p):
        c = np.argwhere(z["pop_codes"][i] != z["pop_codes"][p])
        return "・".join(f"{h + 1}人目の区間{t + 1}" for t, h in c) or "乱数だけ"

    z = load("mut")
    A, sh, par = z["pop_actions"], z["pop_sheltered"], z["pop_parents"][:, 0]
    k = np.flatnonzero(z["pop_op"] == 1)
    diff = (A[k] != A[par[k]]).any(2)
    k, diff = k[diff.any(1)], diff[diff.any(1)]
    first = diff.argmax(1) // 8
    sel = [rng.choice(k[first == 0]), rng.choice(k[first == 1]), rng.choice(k[first >= 2])]
    P, C = sh[par[k]] == 2, sh[k] == 2
    sel2 = [rng.choice(k[P & ~C]), rng.choice(k[P & C]), rng.choice(k[~P & C])]

    def pairs(ids, name, title, tags):
        idx = np.concatenate([par[ids], ids])
        heads = [f"親（地図{z['pop_cmap'][i]}）{t}" for i, t in zip(ids, tags, strict=True)]
        heads += [f"子  変更: {genes(z, i, par[i])}" for i in ids]
        rc.record(cfg, pool, seeker, hider, st, z["pop_cmap"][idx], A[idx], heads, out / f"{name}.mp4", title)

    pairs(np.array(sel), "mut_random", "差し替え：上が親、下が子（無作為に3組）", ["", "", ""])
    pairs(np.array(sel2), "mut_shelter", "差し替えと閉じこもり：上が親、下が子",
          [" 壊れた例", " 残った例", " 新しくできた例"])
    z = load("cross")
    A, sh, pp = z["pop_actions"], z["pop_sheltered"], z["pop_parents"]
    k = np.flatnonzero(z["pop_op"] == 2)
    new = k[(sh[k] == 2) & (sh[pp[k]] < 2).all(1)]
    a, b = rng.choice(k), rng.choice(new)
    idx = np.array([pp[a, 0], pp[a, 1], a, pp[b, 0], pp[b, 1], b])
    heads = [t.format(z["pop_cmap"][i]) for i in (a, b) for t in
             ("親1（地図{}）1人目を使う", "親2 2人目を使う", "子 親1の1人目＋親2の2人目")]
    rc.record(cfg, pool, seeker, hider, st, z["pop_cmap"][idx], A[idx], heads, out / "cross.mp4",
              "組み合わせ：上段は無作為、下段は新しく閉じこもりができた例")
    print("選んだ番号", sel, sel2, a, b, "新しくできた組み合わせ", len(new), "地図", np.unique(z["pop_cmap"][new]))


main()
