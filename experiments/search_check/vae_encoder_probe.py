"""VAE の入口（盤面を 4×4 に縮める CNN）に、盤面の情報がどれだけ残っているか。粗さと学習のさせ方を分けて測る。

使い方: python vae_encoder_probe.py COND [STEPS]
  vae44   : 8周目の VAE の入口、4×4×32（固定）       vae256  : 同じ入口の最後の256個（固定）
  rand44  : 学習していない同じ形の入口、4×4×32（固定）  rand256 : 同じく最後の256個（固定）
  same256 : 同じ形の入口を、位置を当てるように最初から学習（この形で残せる上限の目安）
  same44  : 同じく4×4×32のところから当てる（256個に縮める前の上限）
  full256 : 縮めない CNN（4×4 にしない）で256個にしたものを、位置を当てるように最初から学習
読み取り器は、どれも同じ小さい MLP。学習に使っていない地図の盤面で当てる。
"""
import sys; sys.path[:0] = ["experiments/search_check", "src"]
import copy, time, numpy as np, torch, torch.nn.functional as F
from torch import nn
from wam_hide_and_seek.skills import SkillVAE
from wam_hide_and_seek.skills.board import PrepEpisodes, render
cond, ST = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000
torch.set_num_threads(int(__import__("os").environ.get("TH", 2))); torch.manual_seed(0); rng = np.random.default_rng(0); t0 = time.time()
ds = [np.load(f"output/skills/loop/{f}.npz") for f in ("it5s_top4", "it6s_top4", "it7s_top4", "it8s")]
get = lambda k: torch.as_tensor(np.concatenate([d[k] for d in ds]))
D = {k: get(k) for k in ("walls", "pos", "facing", "box_pos", "box_shape", "box_locked", "held")}
_, wall_id = np.unique(D["walls"].numpy().reshape(len(D["walls"]), -1), axis=0, return_inverse=True); wall_id = wall_id.ravel()
test = np.flatnonzero(wall_id % 5 == 0); train = np.flatnonzero(wall_id % 5 != 0)  # 壁の形が同じ地図は、必ず同じ側
cfg = PrepEpisodes.load("output/skills/loop/it8s.npz").config(); S = cfg.n_seekers


def batch(rows, n, r):
    e = torch.as_tensor(r.choice(rows, n)); t = torch.as_tensor(r.integers(0, 33, n)); ag = torch.as_tensor(r.integers(S, cfg.n_agents, n)); a = torch.arange(n)
    g, _ = render(cfg, D["walls"][e], D["pos"][e, t], D["facing"][e, t], D["box_pos"][e, t], D["box_shape"][e], D["box_locked"][e, t], D["held"][e, t], t, ag)
    pos = D["pos"][e, t].long(); me, mate = pos[a, ag], pos[a, 2 * S + 1 - ag]; box = g[:, 4] + g[:, 5] > 0
    c = me[:, None] + torch.tensor([[-1, 0], [0, 1], [1, 0], [0, -1]])
    free = ~((g[:, 0] > 0) | box)[a[:, None], c[..., 0], c[..., 1]]
    return g, (free.float(), me[:, 0] * 16 + me[:, 1], mate[:, 0] * 16 + mate[:, 1], box.flatten(1).float())


assert cfg.n_hiders == 2 and cfg.n_agents == S + 2
vae = SkillVAE.load("output/skills/runs/loop8s.pt").eval(); enc = copy.deepcopy(vae.encoder)
if cond.startswith(("rand", "same")):
    for m in enc:
        if hasattr(m, "reset_parameters"): m.reset_parameters()
if cond == "full256":
    enc = nn.Sequential(nn.Conv2d(7, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 8, 1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 256, 256), nn.ReLU())
if cond.endswith("44"): enc = enc[:6]
learn = cond in ("same44", "same256", "full256"); enc.requires_grad_(learn)


def pool(rows, n, r):  # 盤面を先に描いてためておく。固定の入口なら、出力もためておく
    out = [batch(rows, 2048, r) for _ in range(n // 2048)]
    with torch.no_grad(): x = torch.cat([g.bool() if learn else enc(g) for g, _ in out])
    return x, [torch.cat(y) for y in zip(*(y for _, y in out), strict=True)]


X, Y = pool(train, 98304, rng); XT, YT = pool(test, 16384, np.random.default_rng(1)); t1 = time.time()
mu, sd = (X.mean(0), X.std(0) + 1e-3) if not learn else (0.0, 1.0)
with torch.no_grad(): d = enc(X[:2].float()).shape[1] if learn else X.shape[1]
net = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Linear(512, 4 + 256 * 3)); par = [*net.parameters(), *(enc.parameters() if learn else [])]
opt = torch.optim.AdamW(par, 2e-3, weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=ST)
f = lambda x: net(enc(x.float()) if learn else (x - mu) / sd).split([4, 256, 256, 256], 1)
near = lambda q, y: (torch.maximum((q // 16 - y // 16).abs(), (q % 16 - y % 16).abs()) <= 1).float().mean()  # noqa: E731


@torch.no_grad()
def score(X, Y):
    acc = []
    for i in torch.arange(len(X)).split(1024):
        o, (y0, y1, y2, y3) = f(X[i]), (y[i] for y in Y)
        top = torch.zeros_like(y3).scatter(1, o[3].topk(int(y3.sum(1).max()), 1).indices, 1.0)
        acc.append([((o[0] > 0) == (y0 > 0)).float().mean(), (o[1].argmax(1) == y1).float().mean(), (o[2].argmax(1) == y2).float().mean(), near(o[2].argmax(1), y2), ((top * y3).sum(1) / y3.sum(1)).mean()])
    return np.array(acc).mean(0) * 100


show = lambda m: f"進めるか {m[0]:.1f}%  自分のマス {m[1]:.1f}%  味方のマス {m[2]:.1f}%（隣まで許すと {m[3]:.1f}%）  箱のマス {m[4]:.1f}%"  # noqa: E731
for s in range(ST):
    i = torch.randint(len(X), (512,)); o = f(X[i]); y0, y1, y2, y3 = (y[i] for y in Y)
    loss = F.binary_cross_entropy_with_logits(o[0], y0) + F.cross_entropy(o[1], y1) + F.cross_entropy(o[2], y2) + 20 * F.binary_cross_entropy_with_logits(o[3], y3)
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
print(f"{cond:8s} {show(score(XT, YT))}   学習に使った盤面では 味方 {score(X[:8192], [y[:8192] for y in Y])[2]:.1f}%  "
      f"（地図 学習{len(np.unique(wall_id[train]))}・評価{len(np.unique(wall_id[test]))}、{ST}回、準備{t1 - t0:.0f}秒＋学習{time.time() - t1:.0f}秒）", flush=True)
