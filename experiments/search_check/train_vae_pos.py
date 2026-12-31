"""VAE を最初から学習する。--pos LAM を付けると、盤面の入口（256個の数字）から味方と箱のマスを当てる損失を足す。

損失 = 行動の再現 + 符号の予測 + LAM ×（味方のマスの交差エントロピー + 20 × 箱のマスの二値交差エントロピーの平均）
位置を当てる部分は学習のときだけ使い、保存する VAE には入れない（skill_vae.pt は今の VAE と同じ形）。
それ以外（データ、割合、選び方、大きさ、学習率）は 8周目の VAE と同じ。--pos 0 が比べる基準。
--enc で盤面の入口の大きさを変えられる（vae_enc.py）。途中で止めても、同じコマンドで最後の保存（--eval-every ごと）から続ける。
使い方: python train_vae_pos.py [train_skill_vae.py と同じ引数] --pos LAM --seed S --enc base|wide|full|out4
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch import nn
sys.path.insert(0, "scripts")
import train_skill_vae as ts
from wam_hide_and_seek import evaluation
from wam_hide_and_seek.skills import BOARD_CHANNELS, BOARD_VECTOR
import vae_enc


def take(flag, default):
    if flag not in sys.argv: return default
    i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i : i + 2]
    return type(default)(v)


lam, seed, enc = take("--pos", 0.0), take("--seed", 0), take("--enc", "base"); assert enc in vae_enc.ENCODERS
data = take("--data", "")  # 方策・ランダムの手順（policy_train.npz など）の置き場所。省くと --out
a = ts.parse_args(); a.out.mkdir(parents=True, exist_ok=True); torch.manual_seed(seed); torch.set_num_threads(1)
assert BOARD_CHANNELS[2] == "teammate" and BOARD_CHANNELS[4:6] == ("box", "locked_box") and a.init is None
cfg, policies = evaluation.load_run(a.run, device=a.device)
model = vae_enc.make(dict(n_channels=len(BOARD_CHANNELS), vector_size=len(BOARD_VECTOR), n_actions=cfg.n_actions, horizon=a.horizon, z_dim=a.z_dim,
                          hidden=a.hidden, latent=a.latent, fsq_levels=a.fsq_levels), enc).to(a.device)
head = nn.Sequential(nn.Linear(model.encoder[6].out_features, 256), nn.ReLU(), nn.Linear(256, 512)).to(a.device)
train, val = ts.datasets(argparse.Namespace(**{**vars(a), "out": Path(data) if data else a.out}), cfg, policies["hider"][a.run.name]); train.rng = np.random.default_rng(seed)
seen = {}; model.encoder.register_forward_hook(lambda m, i, o: seen.update(x=o))  # model.loss の中の入口の出力を使う
opt = torch.optim.Adam([*model.parameters(), *(head.parameters() if lam else [])], lr=a.lr)


def position(x, grid):
    g = grid.flatten(0, 1); out = head(x); mate, box = g[:, 2].flatten(1).argmax(1), g[:, 4:6].sum(1).flatten(1)
    top = torch.zeros_like(box).scatter(1, out[:, 256:].topk(int(box.sum(1).max()), 1).indices, 1.0)
    return (F.cross_entropy(out[:, :256], mate) + 20 * F.binary_cross_entropy_with_logits(out[:, 256:], box),
            (out[:, :256].argmax(1) == mate).float().mean(), ((top * box).sum(1) / box.sum(1)).mean())


@torch.no_grad()
def evaluate(step):
    model.eval(); row = {"step": step, "sec": round(time.time() - t0)}
    for name, s in val.items():
        r = []
        for _ in range(4):
            b = s.sample(a.batch, a.device); m = model.loss(*b); _, pm, pb = position(seen["x"], b[0])
            r.append([m["recon"].item(), m["accuracy"].item(), m["prior_ce"].item(), model.accuracy(*b, "prior_mean"), pm.item(), pb.item()])
        row[name] = [round(float(x), 4) for x in np.mean(r, 0)]
    model.train(); log.write(json.dumps(row) + "\n"); log.flush()
    arch = np.mean([v for k, v in row.items() if k.startswith(("it", "new")) and k.endswith("changed")], 0)
    show = lambda v: f"再現 {v[1] * 100:.1f}% 符号の予測 {v[2]:.2f} 味方 {v[4] * 100:.0f}% 箱 {v[5] * 100:.0f}%"  # noqa: E731
    print(f"[{step}] {row['sec']}秒 探索の手順(動きあり): {show(arch)} | 方策(別の地図): {show(row['policy/changed'])}", flush=True)


start, spent, ck = 0, 0.0, a.out / "last.pt"
if ck.exists():
    d = torch.load(ck, map_location=a.device, weights_only=False); start, spent = d["step"], d["sec"]
    model.load_state_dict(d["model"]); head.load_state_dict(d["head"]); opt.load_state_dict(d["opt"]); train.rng = d["rng"]
    print(f"{start}回から続ける", flush=True)
print(f"入口 {enc}（{sum(p.numel() for p in model.encoder.parameters()):,}個の重み） λ={lam} 乱数 {seed}", flush=True)
t0 = time.time() - spent
with (a.out / "log.jsonl").open("a") as log:
    for step in range(start + 1, a.steps + 1):
        b = train.sample(a.batch, a.device); loss = model.loss(*b)["loss"]
        if lam: loss = loss + lam * position(seen["x"], b[0])[0]
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            evaluate(step); vae_enc.save(model, enc, a.out / "skill_vae.pt")
            torch.save(dict(step=step, sec=time.time() - t0, model=model.state_dict(), head=head.state_dict(), opt=opt.state_dict(), rng=train.rng), a.out / "tmp.pt")
            (a.out / "tmp.pt").replace(ck)
print("完了", flush=True)
