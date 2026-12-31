"""盤面の入口の大きさだけを変えた VAE。1つの変種で変えるのは1か所だけ。

  base : 今のまま（チャンネル 16→32、4×4 に縮める、256個の数字）
  wide : チャンネルを4倍（64→128）。4×4 と 256個はそのまま
  full : 縮めない（16×16 のまま）。チャンネル 16→32 と 256個はそのまま
  out4 : 最後の数字を4倍（1,024個）。チャンネルと 4×4 はそのまま（受け取る側の最初の層も、その分だけ広がる）
"""
import torch
from torch import nn
from wam_hide_and_seek.skills import SkillVAE

ENCODERS = ("base", "wide", "full", "out4")


def make(config, enc="base"):
    vae = SkillVAE(**config); c, h = config["n_channels"], config["hidden"]
    if enc == "base": return vae
    a, b = (64, 128) if enc == "wide" else (16, 32); s = 1 if enc == "full" else 2; out = 4 * h if enc == "out4" else h
    vae.encoder = nn.Sequential(nn.Conv2d(c, a, 3, s, 1), nn.ReLU(), nn.Conv2d(a, b, 3, s, 1), nn.ReLU(), nn.Identity() if enc == "full" else nn.AdaptiveAvgPool2d(4),
                                nn.Flatten(), nn.Linear(b * (256 if enc == "full" else 16), out), nn.ReLU())  # 盤面は 16×16
    if out != h:
        f = out + config["vector_size"]
        vae.gru = nn.GRU(f + config["n_actions"], h, batch_first=True); vae.prior_head[0] = nn.Linear(f, h); vae.decoder[0] = nn.Linear(f + vae.z_dim, h)
    return vae


def save(vae, enc, path): torch.save(dict(config=vae.config, enc=enc, state=vae.state_dict()), path)


def load(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=True); vae = make(d["config"], d.get("enc", "base")).to(device); vae.load_state_dict(d["state"])
    return vae
