"""VAE の入口に残る位置と、位置を動かしたときの符号の変わり方。学習に使っていない評価用の地図で測る。

使い方: python vaepos_probe.py NAME VAE.pt    （読み取り器の学習は探索の手順の盤面、評価は評価用の地図の方策・ランダムの盤面）
"""
import sys; sys.path[:0] = ["src"]
import time, numpy as np, torch, torch.nn.functional as F
from torch import nn
from wam_hide_and_seek.skills import SkillVAE
from wam_hide_and_seek.skills.board import PrepEpisodes, render
name, path = sys.argv[1:3]; torch.set_num_threads(2); torch.manual_seed(0); t0 = time.time()
KEY = ("walls", "pos", "facing", "box_pos", "box_shape", "box_locked", "held")
L = "output/skills/loop/"; V = "output/search_check/vaepos/"
load = lambda fs: {k: torch.as_tensor(np.concatenate([np.load(f)[k] for f in fs])) for k in KEY}  # noqa: E731
A, B = load([L + f"{f}.npz" for f in ("it5s_top4", "it6s_top4", "it7s_top4", "it8s")]), load([V + "policy_val.npz", V + "random_val.npz"])
walls = lambda D: {w.tobytes() for w in np.unique(D["walls"].numpy().reshape(len(D["walls"]), -1), axis=0)}  # noqa: E731
assert not walls(A) & walls(B), "学習と評価で同じ壁の地図がある"
cfg = PrepEpisodes.load(L + "it8s.npz").config(); S = cfg.n_seekers; vae = SkillVAE.load(path).eval()


def boards(D, n, r, times=None):
    e = torch.as_tensor(r.integers(0, len(D["walls"]), n)); t = torch.as_tensor(r.integers(0, 32, n) if times is None else r.choice(times, n)); ag = torch.as_tensor(r.integers(S, cfg.n_agents, n))
    return {k: (D[k][e] if k in ("walls", "box_shape") else D[k][e, t]).clone() for k in KEY}, t, ag


draw = lambda d, t, ag: render(cfg, d["walls"], d["pos"], d["facing"], d["box_pos"], d["box_shape"], d["box_locked"], d["held"], t, ag)  # noqa: E731


@torch.no_grad()
def data(D, n, r, enc):
    X, Y = [], []
    for _ in range(n // 2048):
        g, _ = draw(*boards(D, 2048, r)); X.append(enc(g)); Y.append((g[:, 2].flatten(1).argmax(1), g[:, 4:6].sum(1).flatten(1)))
    return torch.cat(X), *(torch.cat(y) for y in zip(*Y, strict=True))


res = []
for enc in (vae.encoder[:6], vae.encoder):
    X, m, b = data(A, 98304, np.random.default_rng(0), enc); XT, mt, bt = data(B, 16384, np.random.default_rng(1), enc); mu, sd = X.mean(0), X.std(0) + 1e-3
    net = nn.Sequential(nn.Linear(X.shape[1], 512), nn.ReLU(), nn.Linear(512, 512)); ST = 1500
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=ST)
    for _ in range(ST):
        i = torch.randint(len(X), (512,)); o = net((X[i] - mu) / sd)
        loss = F.cross_entropy(o[:, :256], m[i]) + 20 * F.binary_cross_entropy_with_logits(o[:, 256:], b[i]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad(): o = net((XT - mu) / sd)
    top = torch.zeros_like(bt).scatter(1, o[:, 256:].topk(int(bt.sum(1).max()), 1).indices, 1.0)
    res += [(o[:, :256].argmax(1) == mt).float().mean() * 100, ((top * bt).sum(1) / bt.sum(1)).mean() * 100]
# 位置を1つだけ別の空きマスに変えたときの、符号の分布の変化（区切りの歩）
r = np.random.default_rng(3); n = 8192; a = torch.arange(n); base, t, ag = boards(A, n, r, [0, 8, 16, 24]); g, v = draw(base, t, ag)
empty = (g[:, :6].sum(1) == 0).flatten(1).float(); free = base["held"][a, ag] < 0; out = []
with torch.no_grad():
    p = vae.prior(g, v).log_softmax(-1)
    for what in ("味方", "箱1個", "自分"):
        d = {k: x.clone() for k, x in base.items()}; c = torch.multinomial(empty, 1)[:, 0]; c = torch.stack([c // 16, c % 16], 1).to(d["pos"].dtype)
        if what == "箱1個": d["box_pos"][a, torch.as_tensor(r.integers(0, cfg.n_boxes, n))] = c
        else: d["pos"][a, ag if what == "自分" else 2 * S + 1 - ag] = c
        q = vae.prior(*draw(d, t, ag)).softmax(-1); out.append(f"{what} {0.5 * (p.exp() - q).abs().sum(-1)[free].mean() * 100:.1f}%")
print(f"{name:8s} 4×4×32から 味方 {res[0]:.1f}% 箱 {res[1]:.1f}% | 256個から 味方 {res[2]:.1f}% 箱 {res[3]:.1f}% | 動かしたときの符号の変化 {' '.join(out)} "
      f"（ばらけ具合 {-(p.exp() * p).sum(-1).mean():.2f}、{time.time() - t0:.0f}秒）", flush=True)
