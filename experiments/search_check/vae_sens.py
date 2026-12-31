"""味方・箱・自分の位置だけを変えたとき、符号の選び方（事前分布）と行動がどれだけ変わるか。評価側の地図の盤面で測る。"""
import sys; sys.path[:0] = ["experiments/search_check", "src"]; sys.argv = ["x", "vae44", "0"]
import numpy as np, torch
from wam_hide_and_seek.skills import SkillVAE
from wam_hide_and_seek.skills.board import PrepEpisodes, render
torch.set_num_threads(3); r = np.random.default_rng(3); torch.manual_seed(3)
ds = [np.load(f"output/skills/loop/{f}.npz") for f in ("it5s_top4", "it6s_top4", "it7s_top4", "it8s")]
D = {k: torch.as_tensor(np.concatenate([d[k] for d in ds])) for k in ("walls", "pos", "facing", "box_pos", "box_shape", "box_locked", "held")}
cfg = PrepEpisodes.load("output/skills/loop/it8s.npz").config(); S = cfg.n_seekers; n = 8192; a = torch.arange(n)
e = torch.as_tensor(r.choice(len(D["walls"]), n)); t = torch.as_tensor(r.choice([0, 8, 16, 24], n)); ag = torch.as_tensor(r.integers(S, cfg.n_agents, n)); mate = 2 * S + 1 - ag
base = {k: (D[k][e] if k in ("walls", "box_shape") else D[k][e, t]).clone() for k in D}
def draw(d): return render(cfg, d["walls"], d["pos"], d["facing"], d["box_pos"], d["box_shape"], d["box_locked"], d["held"], t, ag)
g0, v0 = draw(base); empty = (g0[:, :6].sum(1) == 0).flatten(1).float()
def cell(): c = torch.multinomial(empty, 1)[:, 0]; return torch.stack([c // 16, c % 16], 1).to(base["pos"].dtype)
def moved(what):
    d = {k: x.clone() for k, x in base.items()}
    if what == "味方": d["pos"][a, mate] = cell()
    if what == "自分": d["pos"][a, ag] = cell()
    if what == "箱1個": d["box_pos"][a, torch.as_tensor(r.integers(0, cfg.n_boxes, n))] = cell()
    return draw(d)
vae = SkillVAE.load("output/skills/runs/loop8s.pt").eval()
from types import SimpleNamespace
import code_rl as cr
ck = torch.load("output/search_check/peval/rl/x4/last.pt", map_location="cpu", weights_only=True)["actor"]; x4 = cr.Actor(vae).eval(); x4.load_state_dict(ck)
free = base["held"][a, ag] < 0
with torch.no_grad():
    for name, f in (("学習前（8周目の VAE）", vae.prior), ("4倍版", x4)):
        p = f(g0, v0).log_softmax(-1); ent = -(p.exp() * p).sum(-1).mean()
        out = []
        for w in ("味方", "箱1個", "自分"):
            q = f(*moved(w)).log_softmax(-1); out.append(f"{w} {0.5 * (p.exp() - q.exp()).abs().sum(-1)[free].mean() * 100:.1f}%")
        print(f"{name}: 位置を変えたとき、選ぶ符号が変わる割合（分布の差） " + "  ".join(out) + f"  （ばらけ具合 {ent:.2f}）", flush=True)
