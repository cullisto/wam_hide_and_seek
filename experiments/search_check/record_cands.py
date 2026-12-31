"""VAE の候補を動画にする（loop8s、評価用の256地図、鬼は seeker2）。

  typical : 得点を見ずに、候補全体から無作為に選んだ6本（地図は別々）
  picked  : 得点で選ばれた手順から無作為に6本（固定した箱で2人とも閉じこもったものは除く）
  shelter : 得点で選ばれた手順のうち、固定した箱で2人とも閉じこもった7本のうち最初の6本
準備の32歩は候補の行動、そのあとは2.5億の方策。準備の終わりで1秒止める。
使い方: python record_cands.py OUT_DIR
"""
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as pl  # noqa: E402
import planner_eval as pe  # noqa: E402
from wam_hide_and_seek.envs import save_video  # noqa: E402
from wam_hide_and_seek.envs.render import StepResult, render_frame, render_timeline  # noqa: E402

CELL, FPS, GAP = 20, 8, 14
FONT = ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", 15)


def text(lines, width):
    im = Image.new("RGB", (width, 24 * len(lines)), "white")
    d = ImageDraw.Draw(im)
    for i, s in enumerate(lines):
        d.text((2, 24 * i), s, fill="black", font=FONT)
    return np.asarray(im)


@torch.no_grad()
def record(cfg, pool, seeker, hider, starts, rows, acts, heads, path, title):
    env = pl.env_from(cfg, pool, pl.take(starts, rows), 0)
    n, S = len(rows), env.is_seeker
    obs, _ = env._observe()
    ss, hs = seeker.initial_state(n * 2), hider.initial_state(n * 2)
    torch.manual_seed(0)
    b0 = env.state.box_pos.copy()
    hist, score, frames = [[] for _ in range(n)], np.zeros(n), []
    w = 16 * CELL

    def draw(t):
        s, tiles = env.state, []
        phase = f"準備 {t}/32" if t <= 32 else f"追跡 {t - 32}/48"
        for i in range(n):
            moved = (s.box_pos[i] != b0[i]).any(-1).sum()
            info = f"{phase}  動いた箱{moved} 固定{s.box_locked[i].sum()}"
            info += f"  得点{score[i]:+.0f}" if t > 32 else ""
            img = render_frame(s.walls[i], s.pos[i], s.facing[i], S, obs["grid"][i][:, 0],
                               CELL, s.box_pos[i], s.box_locked[i], s.held[i], s.box_shape[i])
            tiles.append(np.concatenate([text([heads[i], info], w),
                                         render_timeline(hist[i], cfg.max_steps, w), img]))
        g = np.full((tiles[0].shape[0], GAP, 3), 255, np.uint8)
        bands = []
        for r in range(0, n, 3):
            row = [x for tile in tiles[r : r + 3] for x in (tile, g)][:-1]
            bands += [np.concatenate(row, 1)]
        gap = np.full((GAP, bands[0].shape[1], 3), 255, np.uint8)
        return np.concatenate([text([title], bands[0].shape[1]), bands[0], gap, bands[1]])

    frames += [draw(0)] * FPS
    for t in range(cfg.max_steps):
        a = np.zeros((n, env.n_agents), dtype=np.int64)
        a[:, S], ss = pl.act(seeker, obs, S, ss, "cpu")
        a[:, ~S], hs = pl.act(hider, obs, ~S, hs, "cpu")
        if t < cfg.prep_steps:
            a[:, ~S] = acts[:, t]
        obs, rew, *_ = env.step(a)
        r = rew[:, ~S][:, 0]
        score += r
        for i in range(n):
            hist[i].append(StepResult.PREP if t < cfg.prep_steps else
                           StepResult.HIDDEN if r[i] > 0 else StepResult.FOUND)
        if t + 1 == cfg.max_steps:  # 試合が終わると env は次の試合に変わるので、1歩前の盤面を使う
            env.state, obs = last
        else:
            last = (copy.deepcopy(env.state), obs)
        frames += [draw(t + 1)] * (FPS if t + 1 == cfg.prep_steps else 1)
    frames += [frames[-1]] * FPS
    save_video(path, frames, FPS)
    for t, f in (("prep", FPS + 31), ("end", -1)):
        Image.fromarray(frames[f]).save(Path(path).with_name(Path(path).stem + f"_{t}.png"))
    print(path, len(frames), frames[0].shape, "この試合の得点", score.tolist())


def main():
    out = Path(sys.argv[1])
    cfg, seeker, hider = pl.load(pe.RUN, "cpu")
    seeker.load_state_dict(torch.load("output/search_check/peval/seeker2_0244.pt", map_location="cpu"))
    pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED)
    st, acts, cm, closed, shel = pe.load_dir("output/search_check/branch/loop8s", 256)
    q = np.load("output/search_check/peval/out8/loop8s.npz")
    rng = np.random.default_rng(0)
    m = np.sort(rng.choice(256, 6, replace=False))
    typ = np.array([rng.choice(np.flatnonzero(cm == i)) for i in m])
    inside = np.flatnonzero(q["sheltered"] == 2)[:6]
    pk = np.sort(rng.choice(np.flatnonzero(q["sheltered"] < 2), 6, replace=False))
    mean = lambda i: f"地図{i}  21回平均 {q['fresh'][i]:+.0f}（方策だけ {q['base'][i]:+.0f}）"  # noqa: E731
    jobs = dict(
        typical=(m, acts[typ], [f"地図{i}" for i in m], "VAE の候補から無作為に選んだ6本（得点は見ていない）"),
        picked=(pk, acts[q["pick"][pk]], [mean(i) for i in pk], "得点で選ばれた手順から無作為に6本"),
        shelter=(inside, acts[q["pick"][inside]], [mean(i) for i in inside],
                 "得点で選ばれた手順のうち、固定した箱で2人とも閉じこもったもの"))
    for name, (rows, a, heads, title) in jobs.items():
        record(cfg, pool, seeker, hider, st, rows, a, heads, out / f"{name}.mp4", title)


if __name__ == "__main__":
    main()
