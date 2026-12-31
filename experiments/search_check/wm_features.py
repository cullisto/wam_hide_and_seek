"""世界モデル（盤面の動きの CNN）の中間表現を図にする。出力: output/wm_features/*.png"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "experiments/search_check")
import planner_wm as pw, pipeline as pl
from wam_hide_and_seek.envs.render import render_frame
from wam_hide_and_seek.world_model import record_games
from wam_hide_and_seek.envs import VecHideAndSeek
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 11, "axes.unicode_minus": False})

torch.set_num_threads(6); torch.manual_seed(0)
cfg, sk, hd = pl.load(pw.RUN, "cpu")
pool = pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED)
wm = pw.load_wm("output/dyna_drive/world_model.pt", cfg, "cpu"); dyn = wm.dynamics
env = VecHideAndSeek(cfg, 128, seed=0, map_pool=pool)
rec = record_games(env, sk, hd, np.random.default_rng(0))
out = Path("output/wm_features"); out.mkdir(exist_ok=True)

@torch.no_grad()
def layers(s, a):
    h = dyn.stem(dyn.planes(s, a)); hs = [h]
    for b in dyn.blocks: h = b(h); hs.append(h)
    return hs
def at(h, p): return h[torch.arange(len(h))[:, None], :, p[..., 0], p[..., 1]]
def pca(x, k):
    m = x.mean(0); _, sv, v = torch.linalg.svd(x - m, full_matrices=False)
    return m, v[:k].T, (sv**2 / (sv**2).sum())[:k]

idx = torch.randperm(len(rec))[:4096]
s, a, f, _ = rec.take(idx)
hs = layers(s, a)
nxt = wm.step(s, a)
print("1歩先の正解率 人の位置", (nxt.pos == f.pos).all(-1).float().mean().item(), "箱", (nxt.box_pos == f.box_pos).all(-1).float().mean().item())

# --- 図1: 1つの盤面が、層を進むとどう変わるか。箱を運んでいる隠れる側が動いた場面を選ぶ
moved_box = (f.box_pos != s.box_pos).any(-1).any(-1) & s.holding[:, cfg.n_seekers:].any(-1) & (s.t > 5) & (s.box_locked.any(-1))
g = int(torch.nonzero(moved_box)[0]); print("場面", g, "t", int(s.t[g]), "行動", a[g].tolist())
one = s[torch.tensor([g])]
frame = render_frame(one.walls[0].numpy(), one.pos[0].numpy(), one.facing[0].numpy(), np.arange(4) < 2,
    np.zeros((4, 16, 16), bool), cell=24, box_pos=one.box_pos[0].numpy(), box_locked=one.box_locked[0].numpy(), held=pw.held_index(one)[0].numpy())
fig, ax = plt.subplots(1, 6, figsize=(17, 3.8))
ax[0].imshow(frame); ax[0].set_title("盤面")
for k, h in enumerate(hs):
    cells = h[:512].permute(0, 2, 3, 1).reshape(-1, h.shape[1])
    m, v, r = pca(cells, 3)
    z = (h[:512].permute(0, 2, 3, 1) - m) @ v
    lo, hi = torch.quantile(z.reshape(-1, 3)[:200000], torch.tensor([.02, .98]), dim=0)
    img = ((h[g].permute(1, 2, 0) - m) @ v - lo) / (hi - lo)
    ax[k + 1].imshow(img.clamp(0, 1).numpy()); ax[k + 1].set_title(("入口の層" if k == 0 else f"ブロック{k}の後") + f"\n（上位3成分で{r.sum() * 100:.0f}%）")
for x in ax: x.set_xticks([]); x.set_yticks([])
fig.tight_layout(); fig.savefig(out / "layers.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# --- 図2: 同じ場面の最後の層で、場面による変化が大きい12チャンネル
h = hs[-1]; top = h.var((0, 2, 3)).argsort(descending=True)[:12]
fig, ax = plt.subplots(2, 6, figsize=(15, 5.4))
for x, c in zip(ax.flat, top.tolist()):
    v = h[g, c].numpy(); l = float(h[:, c].abs().quantile(.99)) if h[:, c].numel() < 16e6 else 1
    x.imshow(v, cmap="RdBu_r", vmin=-l, vmax=l); x.set_title(f"チャンネル {c}"); x.set_xticks([]); x.set_yticks([])
fig.tight_layout(); fig.savefig(out / "channels.png", dpi=120); plt.close(fig)

# --- 図3: 人と箱のマスの表現（64次元）を2次元に。色は、次の1歩で本当に起きたこと
def scatter(x, title, h, p, label, names, colors, keep):
    z = at(h, p)[keep]; lab = label[keep]; m, v, r = pca(z, 2); q = ((z - m) @ v).numpy()
    order = np.random.default_rng(0).permutation(len(q))
    few = np.isin(lab.numpy()[order], np.flatnonzero(np.bincount(lab.numpy()) < 200))  # 少ない種類は間引かない
    order = np.concatenate([order[~few][:3000], order[few]])
    for i, (n, c) in enumerate(zip(names, colors)):
        o = order[lab.numpy()[order] == i]; x.scatter(q[o, 0], q[o, 1], s=7, c=c, alpha=.6, label=f"{n}（{int((lab == i).sum())}）", lw=0)
    x.set_title(f"{title}\n（2成分で{r.sum() * 100:.0f}%）"); x.set_xticks([]); x.set_yticks([]); x.legend(fontsize=9, markerscale=2)

def probe(h, p, label, k, keep):
    """線形に読み取れるか: 半分の場面で最小二乗（種類の数の偏りを重みで打ち消す）、残りの場面で種類ごとの正解率の平均。"""
    z = at(h, p); half = (torch.arange(len(z)) < len(z) // 2)[:, None].expand(keep.shape)
    X = torch.cat([z, torch.ones(*z.shape[:2], 1)], 2).double(); tr, te = keep & half, keep & ~half
    A, y = X[tr], label[tr]; w = (1 / torch.bincount(y, minlength=k).clamp(1).double())[y][:, None]
    S = A.std(0) + 1e-6; A = A / S
    W = torch.linalg.solve((A * w).T @ A + 1e-5 * torch.eye(A.shape[1]), (A * w).T @ torch.nn.functional.one_hot(y, k).double())
    pr, t = (X[te] / S @ W).argmax(1), label[te]
    return 100 * float(np.mean([(pr[t == i] == i).double().mean() for i in range(k) if (t == i).any()]))
alive = ~((s.t < cfg.prep_steps)[:, None] & (torch.arange(4) < cfg.n_seekers))
walk = (a >= 1) & (a <= 4) & alive; went = (f.pos != s.pos).any(-1).long()
box = torch.where((f.box_pos != s.box_pos).any(-1), 1, torch.where(f.box_locked != s.box_locked, 2, 0))
fig, ax = plt.subplots(2, 3, figsize=(15, 9.6))
C = ["#4269d0", "#efb118", "#ff725c", "#6cc5b0", "#9c6b4e", "#a463f2", "#97bbf5"]
for r, (lay, name) in enumerate(((0, "入口の層"), (4, "最後の層"))):
    [scatter(ax[r, 0], f"{name}：人のマス（選んだ行動）", hs[lay], s.pos, a, ["止まる", "上", "右", "下", "左", "つかむ", "固定"], C, alive),
        scatter(ax[r, 1], f"{name}：移動を選んだ人のマス", hs[lay], s.pos, went, ["動けなかった", "動けた"], [C[2], C[0]], walk),
        scatter(ax[r, 2], f"{name}：箱のマス", hs[lay], s.box_pos, box, ["そのまま", "動いた", "固定が変わった"], ["#bbbbbb", C[0], C[2]], torch.ones_like(box, dtype=bool))]
fig.tight_layout(); fig.savefig(out / "embedding.png", dpi=120)
print("線形読み取り（当てずっぽう: 移動の可否 50%、箱 33.3%）")
print("  場面の数 動けた/動けない", int(went[walk].sum()), int((1 - went[walk]).sum()), "箱", torch.bincount(box.flatten()).tolist())
for i, h in enumerate(hs):
    print("  入口" if i == 0 else f"  ブロック{i}", "移動の可否 %.1f%%  箱 %.1f%%" % (probe(h, s.pos, went, 2, walk), probe(h, s.box_pos, box, 3, torch.ones_like(box, dtype=bool))))
