"""強化学習した方策（入口と符号を選ぶ部分）を VAE に入れて保存する。 python actor_as_vae.py VAE.pt ACTOR.pt OUT.pt"""
import sys, torch
d = torch.load(sys.argv[1], map_location="cpu", weights_only=True); a = torch.load(sys.argv[2], map_location="cpu", weights_only=True)["actor"]
for k, v in a.items(): k = k.replace("head.", "prior_head."); assert d["state"][k].shape == v.shape; d["state"][k] = v
torch.save(d, sys.argv[3])
