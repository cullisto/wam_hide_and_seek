"""計画の手本（周回の上位4本）を、方策が真似できるかを確かめる。

条件は、真似する側に見えるものだけが違う（ネットワーク・データ・学習量は同じ）:
  view : 本物と同じ視野（半径10・正面135°、壁や箱でさえぎられる）
  full : 盤面全体
入力はどちらも自分中心の 31×31 の窓。準備の32歩だけを学ぶ。90%の地図で学習し、残りで最良の時点を選ぶ。
評価: 学習に使っていない256地図で、準備だけを真似た方策に任せ、追いかけっこは2.5億の方策どうし（planner_eval と同じ）。

使い方: python il_check.py train view|full OUT --demos a.npz ... [--steps N]
        python il_check.py eval OUT NAME.pt ... --starts DIR [--skill VAE.pt]
"""
import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import planner_wm as pw  # noqa: E402  （world_model を読めるようにする）
import pipeline as pl  # noqa: E402
from search_check import cut_off  # noqa: E402
from wam_hide_and_seek.envs import visible_from_windows  # noqa: E402
from wam_hide_and_seek.envs.visibility import build_ray_table  # noqa: E402
from wam_hide_and_seek.ppo import ActorCritic  # noqa: E402
from wam_hide_and_seek.world_model import BoardState, observe  # noqa: E402
from wam_hide_and_seek.world_model.state import blocking_windows, windows  # noqa: E402

R = 15  # 盤面のどこにいても全体が入る


def exact_view(state, cfg, table):
    """本物と同じ見え方。(B, 隠れる側, 21, 21) bool"""
    S = cfg.n_seekers
    block = blocking_windows(state, cfg.view_radius)[:, S:].cpu().numpy()
    return torch.from_numpy(visible_from_windows(block, state.facing[:, S:].cpu().numpy(), table))


def inputs(state, cfg, mode, seen):
    """隠れる側の (B, nh, 7, 31, 31) と (B, nh, 8)"""
    big, S, dev = dataclasses.replace(cfg, view_radius=R), cfg.n_seekers, state.pos.device
    inside = windows(torch.ones_like(state.walls)[:, None], state.pos, R, False)[:, :, 0]
    if mode == "full":
        vis = inside
    else:
        vis = torch.zeros_like(inside)
        p = R - cfg.view_radius
        vis[:, S:, p:-p, p:-p] = seen.to(dev)
    grid, vec, _ = observe(state, vis, big)
    grid, vec = grid[:, S:], vec[:, S:]
    if mode == "view":  # 盤面の外も、元の観測と同じ半径10の範囲だけ
        q = torch.zeros_like(grid[:, :, 2])
        q[..., p:-p, p:-p] = 1
        grid[:, :, 2] *= q
    return grid, vec


def augment(grid, vec, act, k, flip):
    """窓・向き・行動をいっしょに回す（反時計回りに k×90°）・左右に返す。"""
    turn = lambda d: (d - k) % 4  # 上0 右1 下2 左3  # noqa: E731
    grid = torch.rot90(grid, k, (-2, -1))
    order = torch.tensor([turn(d) for d in range(4)], device=grid.device)
    if flip:
        grid = grid.flip(-1)
        order = torch.tensor([0, 3, 2, 1], device=grid.device)[order]
    v = vec.clone()
    v[..., 2 + order] = vec[..., 2:6]
    table = torch.cat([torch.zeros(1, dtype=torch.long, device=grid.device), order + 1,
                       torch.tensor([5, 6], device=grid.device)])
    return grid, v, table[act]


def make_net(cfg, hidden=256):
    return ActorCritic((7, 2 * R + 1, 2 * R + 1), 8, cfg.n_actions, hidden)


def train(args):
    dev = args.device
    cfg, _, _ = pl.load(args.run, "cpu")
    table = build_ray_table(cfg.view_radius, cfg.view_angle)
    ds = [np.load(f) for f in args.demos]
    get = lambda k: np.concatenate([d[k] for d in ds])  # noqa: E731
    d = {k: get(k) for k in ("walls", "pos", "facing", "box_pos", "box_locked", "held", "actions")}
    n = len(d["walls"])
    maps = np.arange(n) // 4  # 4本ずつ同じ地図
    assert (d["pos"][0::4, 0] == d["pos"][3::4, 0]).all()
    T, S = cfg.prep_steps, cfg.n_seekers

    def state(i):  # i: 手本の番号 → (len(i)*T) 個の盤面
        g = lambda k, t=torch.long: torch.as_tensor(d[k][i][:, :T], device=dev).flatten(0, 1).to(t)  # noqa: E731
        return BoardState(torch.as_tensor(d["walls"][i], device=dev).repeat_interleave(T, 0), g("pos"), g("facing"),
                          g("held") >= 0, g("box_pos"), g("box_locked", torch.bool), torch.arange(T, device=dev).repeat(len(i)))

    seen = None
    if args.mode == "view":
        t0, dev0 = time.time(), dev
        dev = "cpu"
        seen = np.concatenate([np.packbits(exact_view(state(np.arange(i, min(i + 512, n))), cfg, table).numpy().reshape(
            -1, 2, cfg.window_size**2), -1) for i in range(0, n, 512)]).reshape(n, T, 2, -1)
        dev = dev0
        print(f"視野の計算 {time.time() - t0:.0f}秒", flush=True)

    def batch(i, k=0, flip=False):
        w = cfg.window_size
        s = None if seen is None else torch.from_numpy(
            np.unpackbits(seen[i].reshape(len(i) * T, 2, -1), axis=-1)[..., : w * w].reshape(-1, 2, w, w).astype(bool))
        grid, vec = inputs(state(i), cfg, args.mode, s)
        act = torch.as_tensor(d["actions"][i][:, :, S:], device=dev).long().flatten(0, 1)
        if k or flip:
            grid, vec, act = augment(grid, vec, act, k, flip)
        seq = lambda x: x.view(len(i), T, 2, *x.shape[2:]).permute(1, 0, 2, *range(3, x.dim() + 1)).flatten(1, 2)  # noqa: E731
        return seq(grid), seq(vec), seq(act)

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    held_out = np.isin(maps, rng.permutation(maps.max() + 1)[: (maps.max() + 1) // 10])
    tr, va = np.flatnonzero(~held_out), np.flatnonzero(held_out)
    va = va[:: max(1, len(va) // 768)]
    net = make_net(cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=args.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(torch.device(dev).type, enabled=dev != "cpu")
    run, best, t0, log = 0.0, 1e9, time.time(), []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        g, v, a = batch(rng.choice(tr, args.batch, replace=False), int(rng.integers(4)), bool(rng.integers(2)))
        with torch.autocast(torch.device(dev).type, dtype=torch.float16, enabled=dev != "cpu"):
            logits = net(g, v, net.initial_state(g.shape[1], dev))[0]
        loss = F.cross_entropy(logits.float().flatten(0, 1), a.flatten())
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run += loss.item()
        if step % args.every == 0 or step == args.steps:
            net.eval()
            nll, hit, cnt, move = 0.0, 0, 0, [0, 0]
            with torch.no_grad():
                for j in range(0, len(va), 64):
                    g, v, a = batch(va[j : j + 64])
                    lo = net(g, v, net.initial_state(g.shape[1], dev))[0].float()
                    nll += F.cross_entropy(lo.flatten(0, 1), a.flatten(), reduction="sum").item()
                    ok = lo.argmax(-1) == a
                    hit, cnt = hit + ok.sum().item(), cnt + a.numel()
                    move = [move[0] + ok[a > 0].sum().item(), move[1] + (a > 0).sum().item()]
            net.train()
            line = (f"{args.mode} {step} 学習 {run / args.every:.3f} 検証 {nll / cnt:.3f} 正解率 {hit / cnt:.3f} "
                    f"止まる以外 {move[0] / move[1]:.3f} {time.time() - t0:.0f}秒")
            print(line, flush=True)
            log.append(line)
            run = 0.0
            if nll / cnt < best:
                best = nll / cnt
                torch.save({"mode": args.mode, "model": net.state_dict(), "step": step, "val": best}, out)


@torch.no_grad()
def rollout(cfg, pool, starts, rows, net, mode, temp, seed, dev, batch, table):
    acts, S = [], cfg.n_seekers
    for j, i in enumerate(range(0, len(rows), batch)):
        r = rows[i : i + batch]
        torch.manual_seed(seed * 1000 + j)
        game = pw.RealGame(cfg, pool, starts, r)
        st = pw.first_state(cfg, pool, starts, r, dev)
        mem = net.initial_state(len(r) * cfg.n_hiders, dev)
        out = np.zeros((len(r), cfg.prep_steps, cfg.n_hiders), dtype=np.int64)
        for t in range(cfg.prep_steps):
            g, v = inputs(st, cfg, mode, exact_view(st, cfg, table) if mode == "view" else None)
            lo, _, mem = net(g.flatten(0, 1)[None], v.flatten(0, 1)[None], mem)
            a = torch.multinomial((lo[0] / temp).softmax(-1), 1).view(len(r), -1)
            out[:, t] = a.cpu().numpy()
            full = torch.zeros(len(r), cfg.n_agents, dtype=torch.long)
            full[:, S:] = a.cpu()
            st = game.step(st, full)
        acts.append(out)
    return np.concatenate(acts)


def evaluate(args):
    dev, M = args.device, args.maps
    cfg, seeker, hider = pl.load(args.run, dev)
    table = build_ray_table(cfg.view_radius, cfg.view_angle)
    pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED)
    starts = pw.load_dir(args.starts, M)[0]
    rows = np.repeat(np.arange(M), pw.REPS)
    play = lambda a, s: pl.play_many(cfg, pool, seeker, hider, starts, rows, a, s, dev, args.batch).reshape(M, -1).mean(1)  # noqa: E731
    base = play(None, 5)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"方策だけ {base.mean():+.1f}（見つかる割合 {(48 - base.mean()) / .96:.1f}%）", flush=True)

    def report(name, acts):
        sc = play(acts, 7)
        env = pl.env_from(cfg, pool, pl.take(starts, rows), 0)
        env._observe = lambda: ({}, np.zeros((len(rows), env.n_agents, env.n_agents), dtype=bool))
        b0 = env.state.box_pos.copy()
        for t in range(cfg.prep_steps):
            full = np.zeros((len(rows), env.n_agents), dtype=np.int64)
            full[:, cfg.n_seekers :] = acts[:, t]
            env.step(full)
        moved = (env.state.box_pos != b0).any(-1).any(-1).mean()
        closed, shel = cut_off(env, only_locked=False) == 2, cut_off(env, only_locked=True) == 2
        d = sc - base
        print(f"{name:<16} 得点 {sc.mean():+.1f}（見つかる割合 {(48 - sc.mean()) / .96:.1f}%） 方策だけとの差 {d.mean():+.1f}±"
              f"{d.std(ddof=1) / M**.5:.1f} 箱を動かした {moved * 100:.0f}% 2人とも囲まれた {closed.mean() * 100:.2f}% 固定した箱で "
              f"{shel.mean() * 100:.2f}%（{len(np.unique(rows[shel]))}地図）", flush=True)
        np.savez_compressed(out / f"{name}.npz", score=sc, base=base, acts=acts.astype(np.int8), closed=closed, sheltered=shel)

    for f in args.files:
        ck = torch.load(f, map_location=dev, weights_only=True)
        net = make_net(cfg).to(dev).eval()
        net.load_state_dict(ck["model"])
        for temp in args.temps:
            report(f"{Path(f).stem}_T{temp}", rollout(cfg, pool, starts, rows, net, ck["mode"], temp, 11, dev, args.batch, table))
    if args.skill:
        vae = pw.SkillVAE.load(args.skill, dev).eval()
        rng = np.random.default_rng(11)
        u = rng.random((len(rows), cfg.prep_steps, cfg.n_hiders))
        uc = rng.random((len(rows), cfg.prep_steps // vae.horizon, cfg.n_hiders))
        report("vae_1hon", pw.propose(cfg, pool, None, "real", vae, starts, rows, u, uc, dev, args.batch)[0])


p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd", required=True)
q = sub.add_parser("train")
q.add_argument("mode", choices=["view", "full"])
q.add_argument("out")
q.add_argument("--demos", nargs="+", required=True)
q.add_argument("--steps", type=int, default=8000)
q.add_argument("--every", type=int, default=500)
q.add_argument("--batch", type=int, default=128)
q.add_argument("--seed", type=int, default=0)
q = sub.add_parser("eval")
q.add_argument("out")
q.add_argument("files", nargs="*")
q.add_argument("--starts", required=True)
q.add_argument("--skill")
q.add_argument("--maps", type=int, default=256)
q.add_argument("--temps", type=float, nargs="+", default=[1.0, 0.5])
q.add_argument("--batch", type=int, default=2048)
for q in sub.choices.values():
    q.add_argument("--device", default="cpu")
    q.add_argument("--threads", type=int, default=4)
    q.add_argument("--run", default=pw.RUN)
if __name__ == "__main__":
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    (train if args.cmd == "train" else evaluate)(args)
