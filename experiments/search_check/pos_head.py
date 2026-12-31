"""学習済みの VAE の入口を固定し、味方と箱のマスを当てる部分だけを学習する（強化学習に位置の損失を足すときの始まり）。
使い方（aiexp の ~/wam_skills で）: python pos_head.py VAE.pt HEAD.pt [train_skill_vae.py と同じ引数]   データは VAE の学習と同じもの・同じ割合
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn
sys.path[:0] = ["scripts", str(Path.home() / "wam_peval")]
import train_skill_vae as ts
from wam_hide_and_seek import evaluation
from wam_hide_and_seek.skills import SkillVAE
sys.argv, (path, save) = [sys.argv[0], *sys.argv[3:]], sys.argv[1:3]
a = ts.parse_args(); torch.manual_seed(0); t0 = time.time()
cfg, policies = evaluation.load_run(a.run, device=a.device)
enc = SkillVAE.load(path).to(a.device).eval().requires_grad_(False).encoder
train, val = ts.datasets(argparse.Namespace(**vars(a)), cfg, policies["hider"][a.run.name]); train.rng = np.random.default_rng(0)
head = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 512)).to(a.device)
opt = torch.optim.Adam(head.parameters(), 2e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.steps)
src = (Path.home() / "wam_peval/code_rl.py").read_text(encoding="utf-8"); ns = {"torch": torch, "nn": nn}  # 強化学習で使う損失そのもの
exec(src[src.index("def position_loss"):src.index("class Extra")], ns); loss_fn = ns["position_loss"]
for step in range(1, a.steps + 1):
    g = train.sample(a.batch, a.device)[0].flatten(0, 1); loss, m, b = loss_fn(head, enc(g), g)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    if step % (a.steps // 4) == 0: print(f"{step}回 損失 {loss.item():.3f} 味方 {m * 100:.1f}% 箱 {b * 100:.1f}%  {time.time() - t0:.0f}秒", flush=True)
with torch.no_grad():
    for name, s in val.items():
        if name.startswith(("policy", "random")):
            r = [[x.item() for x in loss_fn(head, enc(g), g)] for g in (s.sample(a.batch, a.device)[0].flatten(0, 1) for _ in range(4))]
            print("別の地図", name, "損失 {:.3f} 味方 {:.1%} 箱 {:.1%}".format(*np.mean(r, 0)))
torch.save({"head": head.state_dict()}, save)
