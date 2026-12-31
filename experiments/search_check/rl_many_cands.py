"""候補を増やした計画: 得点、閉じこもる候補の数、選ばれた手順。  RUN ACTOR.pt|none OUT_DIR M K [地図の区切り]

世界モデルの中で K 本を作って採点し、最初の N 本（64・256・…・K）だけを使った計画を、同じ候補の中で比べる。
配り方: 全部1回 → 上位 N/4 に+4回 → 上位 N/16 に+16回（候補1本あたり3回。N=64 なら 7d・7k と同じ）。
選んだ手順は、最後に本物の環境で21回遊び直す。地図の区切りごとに保存し、同じコマンドで続きから。
"""
import dataclasses, sys, time
from pathlib import Path
import numpy as np
argv, sys.argv = sys.argv, ["x"]
import torch, pipeline as pl, planner_wm as pw, code_rl as cr
torch.set_num_threads(1); D = "cuda"; run, actor, out = argv[1], argv[2], Path(argv[3]); M, K = map(int, argv[4:6]); C = int(argv[6]) if len(argv) > 6 else 8
out.mkdir(parents=True, exist_ok=True); sizes = [n for n in (64, 256, 1024) if n <= K]
cfg, seeker, hider = pl.load(run, D); pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED); wm = pw.load_wm("dyna/wm/world_model.pt", cfg, D)
st = pw.load_dir("branch/loop8s", 256)[0]; vae = pw.SkillVAE.load(__import__("os").environ.get("SKILL", "loop8s.pt"), D).eval()
prior = vae.prior if actor == "none" else cr.load_actor(vae, actor, D).eval().forward
S, A, nh, T0, H = cfg.n_seekers, cfg.n_agents, cfg.n_hiders, cfg.prep_steps, vae.horizon
amp = lambda: torch.autocast("cuda", dtype=torch.float16)  # noqa: E731


def policies(grid, vec, ms, mh, n):
    with amp():
        ls, _, ms = seeker(grid[:, :S].flatten(0, 1)[None], vec[:, :S].flatten(0, 1)[None], ms)
        lh, _, mh = hider(grid[:, S:].flatten(0, 1)[None], vec[:, S:].flatten(0, 1)[None], mh)
    return torch.cat([torch.multinomial(x[0].float().softmax(-1), 1).view(n, -1) for x in (ls, lh)], 1), ms, mh


def step(state, act):
    with amp():
        state = wm.step(state, act); seen = wm.visible(state)
    return (state, *pw.observe(state, seen, cfg))


@torch.no_grad()
def prepare(rows):
    n = len(rows); state = pw.first_state(cfg, pool, st, rows, D); shape = torch.as_tensor(np.array(st["box_shape"][rows]), device=D)
    ms, mh = seeker.initial_state(n * S, D), hider.initial_state(n * nh, D); grid, vec, _ = pw.observe(state, wm.visible(state), cfg)
    acts = torch.zeros(n, T0, nh, dtype=torch.int64, device=D)
    for t in range(T0):
        act, ms, mh = policies(grid, vec, ms, mh, n); held = pw.held_index(state)
        views = [pw.render(cfg, state.walls, state.pos, state.facing, state.box_pos, shape, state.box_locked, held, state.t, torch.full((n,), S + j, device=D)) for j in range(nh)]
        g, v = (torch.stack(x, 1).flatten(0, 1) for x in zip(*views, strict=True))
        if t % H == 0: z = vae.code_vector(torch.multinomial(prior(g, v).float().softmax(-1), 1)[:, 0]).to(g)
        acts[:, t] = act[:, S:] = torch.multinomial(vae.decode(g, v, z).float().softmax(-1), 1).view(n, nh)
        state, grid, vec, _ = step(state, act)
    return acts.cpu().numpy(), dict(state=state, ms=ms, mh=mh, grid=grid, vec=vec)


@torch.no_grad()
def chase(snap, idx):
    res = []
    for i in torch.as_tensor(idx, device=D).split(8192):
        n = len(i); pick = lambda m, a: m.view(m.shape[0], -1, a, *m.shape[2:])[:, i].flatten(1, 2)  # noqa: E731
        state = snap["state"][i]; ms, mh, grid, vec, score = pick(snap["ms"], S), pick(snap["mh"], nh), snap["grid"][i], snap["vec"][i], torch.zeros(n, device=D)
        for _ in range(T0, cfg.max_steps):
            act, ms, mh = policies(grid, vec, ms, mh, n); state, grid, vec, found = step(state, act)
            score += torch.where(found, -1.0, 1.0)
        res.append(score.cpu().numpy())
    return np.concatenate(res)


t0 = time.time()
for m0 in range(0, M, C):
    f = out / f"part{m0:03d}.npz"
    if f.exists(): continue
    m = min(C, M - m0); torch.manual_seed(5000 + m0); rows = np.repeat(np.arange(m0, m0 + m), K); acts, snap = prepare(rows); n = len(rows)
    env = pl.env_from(cfg, pool, pl.take(st, rows), 0); env._observe = lambda: ({}, np.zeros((n, A, A), dtype=bool))
    for t in range(T0):
        a = np.zeros((n, A), dtype=np.int64); a[:, S:] = acts[:, t]; env.step(a)
    res = {k: pw.cut_off(env, only_locked=v).reshape(m, K).astype(np.int8) for k, v in (("closed", False), ("shel", True))}
    res["agree"] = (snap["state"].box_pos.cpu().numpy() == np.array(env.state.box_pos)).all((1, 2)).mean()
    base = np.arange(m)[:, None] * K; first = chase(snap, np.arange(n)).reshape(m, K); res["first"] = first.astype(np.int8)
    for N in sizes:
        tot, cnt = first[:, :N].copy(), np.ones((m, N)); g = np.random.default_rng(m0).random((m, N)) * 1e-6
        for size, reps in ((N // 4, 4), (N // 16, 16)):
            top = np.argsort(-np.where(cnt == cnt.max(1, keepdims=True), tot / cnt + g, -99), 1)[:, :size]
            s = chase(snap, np.repeat((base + top).ravel(), reps)).reshape(m, size, reps).sum(2)
            np.put_along_axis(tot, top, np.take_along_axis(tot, top, 1) + s, 1); np.put_along_axis(cnt, top, np.take_along_axis(cnt, top, 1) + reps, 1)
        p = np.where(cnt == cnt.max(1, keepdims=True), tot / cnt + g, -99).argmax(1)
        res[f"pick{N}"], res[f"sel{N}"], res[f"acts{N}"] = p, (tot / cnt)[np.arange(m), p], acts[base[:, 0] + p]
    np.savez_compressed(out / "tmp.npz", **res); (out / "tmp.npz").replace(f)
    print(f"{m0 + m}/{M}地図 {time.time() - t0:.0f}秒 箱の一致 {res['agree']:.4f} 選んだときの得点 " + " ".join(f"{N}本 {res[f'sel{N}'].mean():+.1f}" for N in sizes)
          + " 固定で閉じこもりを選んだ地図 " + " ".join(str((res["shel"][np.arange(m), res[f"pick{N}"]] == 2).sum()) for N in sizes), flush=True)
parts = [np.load(out / f"part{m0:03d}.npz") for m0 in range(0, M, C)]; fin = {}
for N in sizes:  # 選んだ手順を、本物の環境で遊び直す
    ac = np.concatenate([p[f"acts{N}"] for p in parts])
    fin[f"fresh{N}"] = pl.play_many(cfg, pool, seeker, hider, st, np.repeat(np.arange(M), 21), np.repeat(ac, 21, 0), 7, D, 2048).reshape(M, 21).mean(1)
np.savez_compressed(out / "final.npz", **fin); print("本物で遊び直し", {k: round(float(v.mean()), 2) for k, v in fin.items()}, f"{time.time() - t0:.0f}秒", flush=True)
