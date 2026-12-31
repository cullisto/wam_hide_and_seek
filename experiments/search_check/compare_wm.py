"""planner_wm.py の結果を、地図ごとの対で比べる。"""
import numpy as np
d = {n: np.load(f"output/search_check/peval/wm/{n}.npz") for n in ("base_wm", "base_real", "ppo_wm", "ppo_real", "mixed_wm", "mixed_real", "warm_wm")}
se = lambda x: f"{x.mean():+.2f}±{x.std(ddof=1) / np.sqrt(len(x)):.2f}"
for k, v in d.items():
    print(f"{k:<11} 計画なし {v['base'].mean():+.2f} 計画 {v['fresh'].mean():+.2f}  差 {se(v['fresh'] - v['base'])}  固定で2人閉じこもり {(v['sheltered'] == 2).sum()} 囲まれ {(v['closed'] == 2).sum()}")
for p in ("base", "ppo", "mixed"):
    a, b = d[p + "_wm"], d[p + "_real"]
    print(p, "世界モデル−本物", se(a["fresh"] - b["fresh"]), "同じ手順を選んだ地図", int((a["acts"] == b["acts"]).all((1, 2)).sum()))
print("計画なし mixed−ppo", se(d["mixed_wm"]["base"] - d["ppo_wm"]["base"]), " warm−ppo", se(d["warm_wm"]["base"] - d["ppo_wm"]["base"]))
for s in ("wm", "real"): print("計画あり mixed−ppo", s, se(d["mixed_" + s]["fresh"] - d["ppo_" + s]["fresh"]))
print("計画あり warm−ppo wm", se(d["warm_wm"]["fresh"] - d["ppo_wm"]["fresh"]), " base−mixed wm", se(d["base_wm"]["fresh"] - d["mixed_wm"]["fresh"]))
g = lambda p: d[p + "_wm"]["fresh"] - d[p + "_wm"]["base"]
print("計画の効果の差 mixed−ppo", se(g("mixed") - g("ppo")))
