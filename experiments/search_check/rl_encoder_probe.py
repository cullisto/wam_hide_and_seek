"""符号を選ぶ方策の CNN の中に、盤面の情報がどれだけ残っているか（別の地図の盤面で、小さい読み取り器が当てられる割合）。"""
import sys; sys.path[:0] = ["experiments/search_check", "src"]; argv, sys.argv = sys.argv, ["x"]
import numpy as np, torch, torch.nn.functional as F
from torch import nn
import code_rl as cr, pipeline as pl, planner_wm as pw
from wam_hide_and_seek.skills.board import render
torch.set_num_threads(6); torch.manual_seed(0); r = np.random.default_rng(0)
cfg, *_ = pl.load(pw.RUN, "cpu"); vae = pw.SkillVAE.load("output/skills/runs/loop8s.pt").eval()
act = cr.Actor(vae).eval(); act.load_state_dict(torch.load("output/search_check/peval/rl/probe/now.pt", map_location="cpu", weights_only=True)["actor"])
ds = [np.load(f"output/skills/loop/{f}.npz") for f in ("it5s_top4", "it6s_top4", "it7s_top4", "it8s")]
get = lambda k: np.concatenate([d[k] for d in ds])
n = len(get("walls")); i = np.repeat(np.arange(n), 2); t = r.integers(0, 33, len(i)); T = torch.as_tensor
walls, pos, bp = T(get("walls")[i]), T(get("pos")[i, t]).long(), T(get("box_pos")[i, t]).long()
g, v = render(cfg, walls, pos, T(get("facing")[i, t]).long(), bp, T(get("box_shape")[i]).long(), T(get("box_locked")[i, t]), T(get("held")[i, t]).long(), T(t), torch.full((len(i),), 2))
te = T((i // 4) % 5 == 0)
box = (g[:, 4] + g[:, 5] > 0); me = pos[:, 2]; rows = torch.arange(len(i))
d = torch.tensor([[-1, 0], [0, 1], [1, 0], [0, -1]]); c = me[:, None] + d
free = ~(walls | box)[rows[:, None], c[..., 0], c[..., 1]]
Y = {"上下左右に進めるか": (free.float(), "bin"), "自分のマス": (me[:, 0] * 16 + me[:, 1], "cell"), "味方のマス": (pos[:, 3, 0] * 16 + pos[:, 3, 1], "cell"), "箱のマス": (box.flatten(1).float(), "box")}
conv = lambda e: nn.Sequential(*list(e)[:6])
with torch.no_grad():
    run = lambda f: torch.cat([f(x) for x in g.split(1024)])
    X = {"CNN 4×4×32(512)": run(conv(act.encoder)), "最後の256個": run(act.encoder), "学習前の256個": run(copy) if (copy := cr.Actor(vae).eval().encoder) else None}
for k, x in X.items():
    x = (x - x[~te].mean(0)) / (x[~te].std(0) + 1e-3); out = []
    net = nn.Sequential(nn.Linear(x.shape[1], 512), nn.ReLU(), nn.Linear(512, 4 + 256 * 3)); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
    tr = torch.nonzero(~te)[:, 0]; ST = 1300; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=ST)
    for s in range(ST):
        j = tr[torch.randint(len(tr), (512,))]; o = net(x[j]).split([4, 256, 256, 256], 1)
        L = [F.binary_cross_entropy_with_logits(a, y[j]) if m == "bin" else F.cross_entropy(a, y[j]) if m == "cell" else 20 * F.binary_cross_entropy_with_logits(a, y[j]) for a, (y, m) in zip(o, Y.values())]
        opt.zero_grad(); sum(L).backward(); opt.step(); sch.step()
    with torch.no_grad(): o = net(x[te]).split([4, 256, 256, 256], 1)
    for a, (name, (y, m)) in zip(o, Y.items()):
        y = y[te]
        if m == "bin": s = ((a > 0) == (y > 0)).float().mean()
        elif m == "cell":
            s = (a.argmax(1) == y).float().mean(); q = a.argmax(1)
            dist = torch.maximum((q // 16 - y // 16).abs(), (q % 16 - y % 16).abs()).float(); near = f"{(dist <= 2).float().mean() * 100:.0f}% (2マス以内)"
            out.append(near)
        else:
            q = y.sum(1).long().max(); top = a.topk(q, 1).indices; s = (y.gather(1, top).sum(1) / y.sum(1)).mean()
        out.append(f"{name} {s * 100:.1f}%")
    if k == "CNN 4×4×32(512)":  # 比べる相手: いちばん多いマスをいつも答える
        for name in ("自分のマス", "味方のマス"): print("  常に同じ答え", name, "%.1f%%" % ((Y[name][0][te] == Y[name][0][~te].mode().values).float().mean() * 100))
        print("  箱を無作為に選んだ場合 %.1f%%" % (box[te].flatten(1).float().mean() / (~walls[te]).float().mean() * 100))
    print(k, " / ".join(out), flush=True)
print("進めるかを常に多い方で答えた場合 %.1f%%" % (max(free[te].float().mean(), 1 - free[te].float().mean()) * 100))
