"""意思決定時プランニングを、世界モデルの中だけで行う（計画に本物の環境を使わない）。

地図ごとに:
  1. 開始の盤面から、skill VAE で準備32歩の手順を64本作る（盤面の変化は世界モデルが予測する）。
  2. 予測した最後の盤面が同じものをまとめ、得点で1本に絞る: 1回 → 上位16に+4回 → 上位4に+16回
     （planner_eval.py と同じ配り方。試合は世界モデルの中で、方策どうしが遊ぶ）。
  3. 選んだ1本の行動列を、本物の環境で21回遊んで測る。基準は、準備から方策だけで遊んだ得点。
計画は盤面全体（鬼の位置も）を使う。sim=real なら、1と2も本物の環境で行う（比べる相手）。

使い方: python planner_wm.py OUT --skill VAE.pt --starts DIR --wm world_model.pt \\
          NAME=RUN:SIM [NAME=RUN:SIM ...]   （RUN は隠れる側の方策の checkpoint.pt がある所、SIM は wm か real）
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wam_hide_and_seek  # noqa: E402

for extra in (HERE / "dyna_pkg", HERE.parents[1] / ".claude/worktrees/dyna/src/wam_hide_and_seek"):
    if (extra / "world_model").exists():  # feat/dyna の世界モデルを、コピーせずに読む
        wam_hide_and_seek.__path__.append(str(extra))
        break
import pipeline as pl  # noqa: E402
from evolve_eval import draw  # noqa: E402
from planner_eval import REPS, RUN, load_dir  # noqa: E402
from search_check import FIELDS, cut_off  # noqa: E402
from wam_hide_and_seek.skills import SkillVAE  # noqa: E402
from wam_hide_and_seek.skills.board import render  # noqa: E402
from wam_hide_and_seek.world_model import BoardState, WorldModel, observe  # noqa: E402
from wam_hide_and_seek.world_model.state import front_cells  # noqa: E402


class RealGame:
    """世界モデルと同じ形で、本物のルールで1歩進める。"""

    def __init__(self, cfg, pool, starts, rows):
        self.env = pl.env_from(cfg, pool, pl.take(starts, rows), 0)
        n, a = len(rows), self.env.n_agents
        self.env._observe = lambda: ({}, np.zeros((n, a, a), dtype=bool))

    def step(self, state, actions):
        self.env.step(actions.cpu().numpy())
        return BoardState.from_env(self.env, state.pos.device)


def held_index(state):
    """持っている箱の番号（なければ -1）。持っている箱は、いつも正面のマスにある。"""
    hit = (front_cells(state)[:, :, None] == state.box_pos[:, None]).all(-1)
    return torch.where(state.holding & hit.any(-1), hit.long().argmax(-1), -1)


def key(state):
    n = len(state.t)
    parts = (state.pos, state.facing, state.box_pos, state.box_locked, state.holding)
    return torch.cat([p.reshape(n, -1).long() for p in parts], 1).cpu().numpy().astype(np.int8)


def first_state(cfg, pool, starts, rows, device):
    return BoardState.from_env(pl.env_from(cfg, pool, pl.take(starts, rows), 0), device)


@torch.no_grad()
def propose(cfg, pool, wm, sim, vae, starts, rows, u, uc, device, batch):
    """VAE の手順を sim の中で作る。返り値は行動列と、（予測した）最後の盤面。"""
    H, S, nh = vae.horizon, cfg.n_seekers, cfg.n_hiders
    acts, finals = [], []
    for i in range(0, len(rows), batch):
        r = rows[i : i + batch]
        n = len(r)
        state = first_state(cfg, pool, starts, r, device)
        game = wm if sim == "wm" else RealGame(cfg, pool, starts, r)
        shape = torch.as_tensor(np.array(starts["box_shape"][r]), device=device)
        ut, uct = (torch.as_tensor(x[i : i + batch], device=device) for x in (u, uc))
        out = torch.zeros(n, cfg.prep_steps, nh, dtype=torch.int64, device=device)
        for t in range(cfg.prep_steps):
            held = held_index(state)
            views = [render(cfg, state.walls, state.pos, state.facing, state.box_pos, shape,
                            state.box_locked, held, state.t, torch.full((n,), S + j, device=device))
                     for j in range(nh)]
            grid, vec = (torch.stack(x, 1).flatten(0, 1) for x in zip(*views, strict=True))
            if t % H == 0:
                z = vae.code_vector(draw(vae.prior(grid, vec), uct[:, t // H].flatten())).to(grid)
            out[:, t] = draw(vae.decode(grid, vec, z), ut[:, t].flatten()).view(n, nh)
            full = torch.zeros(n, cfg.n_agents, dtype=torch.int64, device=device)
            full[:, S:] = out[:, t]
            state = game.step(state, full)
        acts.append(out.cpu().numpy())
        finals.append(key(state))
    return np.concatenate(acts), np.concatenate(finals)


@torch.no_grad()
def play_wm(cfg, pool, wm, seeker, hider, starts, rows, acts, seed, device, batch):
    """世界モデルの中で最後まで遊んだ、隠れる側の得点。"""
    total = []
    S = cfg.n_seekers
    for j, i in enumerate(range(0, len(rows), batch)):
        r = rows[i : i + batch]
        n = len(r)
        plan = torch.as_tensor(acts[i : i + batch], device=device)
        torch.manual_seed(seed * 1000 + j)
        state = first_state(cfg, pool, starts, r, device)
        ms, mh = seeker.initial_state(n * S, device), hider.initial_state(n * cfg.n_hiders, device)
        grid, vec, _ = observe(state, wm.visible(state), cfg)
        score = torch.zeros(n, device=device)
        for t in range(cfg.max_steps):
            ls, _, ms = seeker(grid[:, :S].flatten(0, 1)[None], vec[:, :S].flatten(0, 1)[None], ms)
            lh, _, mh = hider(grid[:, S:].flatten(0, 1)[None], vec[:, S:].flatten(0, 1)[None], mh)
            a = torch.cat([torch.multinomial(x[0].softmax(-1), 1).view(n, -1) for x in (ls, lh)], 1)
            if t < cfg.prep_steps:
                a[:, S:] = plan[:, t]
            state = wm.step(state, a)
            grid, vec, found = observe(state, wm.visible(state), cfg)
            if t >= cfg.prep_steps:
                score += torch.where(found, -1.0, 1.0)
        total.append(score.cpu().numpy())
    return np.concatenate(total)


def load_wm(path, cfg, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    assert type(cfg)(**ck["env_cfg"]) == cfg, "世界モデルを学習した環境の設定が違う"
    wm = WorldModel(cfg, **ck["sizes"]).to(device).eval()
    wm.load_state_dict(ck["model"])
    return wm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("conds", nargs="+")
    p.add_argument("--skill", required=True)
    p.add_argument("--starts", required=True)
    p.add_argument("--wm", required=True)
    p.add_argument("--maps", type=int, default=256)
    p.add_argument("--cands", type=int, default=64)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--run", default=RUN, help="鬼の方策と環境の設定")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev, M, K = args.device, args.maps, args.cands
    cfg, seeker, _ = pl.load(args.run, dev)
    pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED)
    starts = load_dir(args.starts, M)[0]
    vae = SkillVAE.load(args.skill, dev).eval()
    wm = load_wm(args.wm, cfg, dev)
    rng = np.random.default_rng(0)
    rows = np.repeat(np.arange(M), K)
    u = rng.random((M * K, cfg.prep_steps, cfg.n_hiders))
    uc = rng.random((M * K, cfg.prep_steps // vae.horizon, cfg.n_hiders))
    made = {}
    for sim in ("wm", "real"):  # 手順の乱数は共通。世界モデルの誤りを測るため、両方で作る
        made[sim] = propose(cfg, pool, wm, sim, vae, starts, rows, u, uc, dev, args.batch)
    same_a = (made["wm"][0] == made["real"][0]).all((1, 2)).mean()
    same_f = (made["wm"][1] == made["real"][1]).all(1).mean()
    lines = [f"世界モデルと本物で作った手順の一致: 行動列 {same_a * 100:.2f}%、最後の盤面 {same_f * 100:.2f}%"]
    print(lines[0], flush=True)
    chase = cfg.max_steps - cfg.prep_steps
    seen = lambda s: (chase - s) / (2 * chase) * 100  # noqa: E731
    bases = {}
    for item in args.conds:
        name, spec = item.split("=", 1)
        run, sim = spec.rsplit(":", 1)
        t0 = time.time()
        cfg2, _, hider = pl.load(run, dev)
        assert cfg2 == cfg, "環境の設定が違う"
        real = lambda r, a, s: pl.play_many(  # noqa: E731
            cfg, pool, seeker, hider, starts, r, a, s, dev, args.batch)
        play = real if sim == "real" else lambda r, a, s: play_wm(
            cfg, pool, wm, seeker, hider, starts, r, a, s, dev, args.batch)
        if run not in bases:
            bases[run] = real(np.repeat(np.arange(M), REPS), None, 5).reshape(M, REPS).mean(1)
        base = bases[run]
        acts, final = made[sim]
        keep = np.concatenate([m * K + np.sort(np.unique(final[m * K : (m + 1) * K], axis=0,
                                                          return_index=True)[1]) for m in range(M)])
        acts, cm = acts[keep], rows[keep]
        total, plays, tie = np.zeros(len(cm)), np.zeros(len(cm), dtype=int), np.random.default_rng(1)

        def add(idx, reps, tag):
            r = np.repeat(idx, reps)
            np.add.at(total, r, play(cm[r], acts[r], tag))
            np.add.at(plays, r, 1)

        def top(idx_all, size):
            mean, res = total / np.maximum(plays, 1), []
            for m in range(M):
                idx = idx_all[cm[idx_all] == m]
                res.append(idx[np.lexsort((tie.random(len(idx)), -mean[idx]))][:size])
            return np.concatenate(res)

        idx = np.arange(len(cm))
        add(idx, 1, 1)
        for size, reps, tag in ((16, 4, 2), (4, 16, 3)):
            idx = top(idx, size)
            add(idx, reps, tag)
        pick = top(idx, 1)
        sel = (total / plays)[pick]
        fresh = real(np.repeat(cm[pick], REPS), np.repeat(acts[pick], REPS, 0), 7).reshape(M, REPS).mean(1)
        # 選んだ手順を本物の環境で動かしたときの、準備の終わり
        env = pl.env_from(cfg, pool, pl.take(starts, np.arange(M)), 0)
        env._observe = lambda: ({}, np.zeros((M, env.n_agents, env.n_agents), dtype=bool))
        for t in range(cfg.prep_steps):
            full = np.zeros((M, env.n_agents), dtype=np.int64)
            full[:, cfg.n_seekers :] = acts[pick][:, t]
            env.step(full)
        closed, shel = cut_off(env, only_locked=False), cut_off(env, only_locked=True)
        np.savez_compressed(out / f"{name}.npz", pick=pick, sel=sel, fresh=fresh, base=base, closed=closed,
                            sheltered=shel, cmap=cm[pick], acts=acts[pick], total=total, plays=plays)
        d = fresh - base
        lines.append(
            f"{name:<14} 採点 {sim:<4} 候補 {len(cm) / M:.1f}/地図 | 選んだときの得点 {sel.mean():+.1f} | "
            f"本物で遊び直し {fresh.mean():+.1f}（見られた割合 {seen(fresh.mean()):.1f}%） | 方策だけ "
            f"{base.mean():+.1f}（{seen(base.mean()):.1f}%） | 差 {d.mean():+.1f}±{d.std(ddof=1) / np.sqrt(M):.1f}"
            f"（上回る地図 {(d > 0).sum()}/{M}） | 選んだ手順: 2人とも囲まれた {(closed == 2).sum()}、"
            f"固定した箱で {(shel == 2).sum()} | {time.time() - t0:.0f}秒")
        print(lines[-1], flush=True)
        (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
