"""枝分かれの下調べ: 準備中の途中の状態から何度もやり直すと、閉じこもりが多く作られるか。

地図ごとに同じ開始状態から 64 本の行動列を走らせる（隠れる側2人は一様ランダム）。
  random  : 64本を最後まで独立に走らせる（前回と同じ作り方）。
  novelty : 4歩ごとに、64本の今の状態を「セル」にまとめ、その地図でこれまでに
            少ししか見ていないセルの状態ほど選ばれやすくして、64本を選び直す
            （Go-Explore の考え方。報酬も、閉じこもりかどうかも使わない）。
計算量（環境のステップ数）はどちらも同じ。準備の終わりに、鬼が歩いて行けない
隠れる側の人数を数える。追いかけっこは遊ばせないので方策は使わない。
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from prep_tools import state_keys, transpose
from search_check import FIELDS, cut_off
from wam_hide_and_seek.envs import EnvConfig, MapPool, VecHideAndSeek
from wam_hide_and_seek.evaluation import EVAL_MAP_SEED
from wam_hide_and_seek.ppo import load_checkpoint
from wam_hide_and_seek.ppo.rollout import team_obs


def cell_keys(env, kind):
    """各環境の状態を表すセル（整数のハッシュ）。"""
    s = env.state
    parts = [s.box_pos[..., 0] * 16 + s.box_pos[..., 1], s.box_locked.astype(np.int64)]
    if kind == "box_hider":
        h = s.pos[:, ~env.is_seeker] // 4  # 隠れる側の位置を 4x4 マスに粗くする
        parts.append(np.sort(h[..., 0] * 4 + h[..., 1], axis=1))
    flat = np.concatenate(parts, axis=1)
    return [hash(row.tobytes()) for row in flat]


def run_chunk(cfg, pool, n_maps, k, method, seed, every, hider=None, tau=1.0, proposer=None):
    b = n_maps * k
    env = VecHideAndSeek(cfg, b, map_pool=pool, seed=seed)
    env.reset()
    first = np.repeat(np.arange(n_maps) * k, k)
    for f in FIELDS:
        setattr(env.state, f, getattr(env.state, f)[first].copy())
    closed0 = cut_off(env, only_locked=False)
    starts = {f: getattr(env.state, f)[:: k].copy() for f in FIELDS}
    a, nh = env.n_agents, cfg.n_hiders
    hist = np.zeros((b, cfg.prep_steps, nh), dtype=np.int8)
    if hider is None:
        # 観測は使わないので計算を省く（準備中の報酬は0なので見える/見えないも要らない）。
        env._observe = lambda: ({}, np.zeros((b, a, a), dtype=bool))
    else:
        # 方策で候補を作る: 隠れる側の方策の行動の確率を温度 tau で平らにして選ぶ。
        obs = env._observe()[0]
        hs = hider.initial_state(b * nh)
    if proposer is not None:
        # skill VAE で候補を作る: H 歩ごとに事前分布から z を引き、復号器で1歩ずつ行動を出す。
        proposer.reset(b)

    def reorder(new_idx):
        nonlocal obs, hs, hist
        hist = hist[new_idx]
        if proposer is not None:
            proposer.reorder(new_idx)
        if hider is not None:
            obs = {key: v[new_idx] for key, v in obs.items()}
            hs = hs[:, torch.from_numpy((new_idx[:, None] * nh + np.arange(nh)).ravel())]
    rng = np.random.default_rng(seed)
    archives = [dict() for _ in range(n_maps)]
    tt = method.endswith("_tt")
    cell = method.removesuffix("_tt")
    tables = [set() for _ in range(n_maps)]
    if tt:
        for m, key in enumerate(state_keys(env)[::k]):
            tables[m].add(key)
    n_dup = 0
    for t in range(cfg.prep_steps):
        if cell != "random" and t > 0 and t % every == 0:
            keys = cell_keys(env, cell)
            new_idx = np.empty(b, dtype=np.int64)
            for m in range(n_maps):
                arch = archives[m]
                ks = keys[m * k : (m + 1) * k]
                for key in ks:
                    arch[key] = arch.get(key, 0) + 1
                w = np.array([1 / np.sqrt(arch[key]) for key in ks])
                new_idx[m * k : (m + 1) * k] = m * k + rng.choice(k, size=k, p=w / w.sum())
            for f in FIELDS:
                setattr(env.state, f, getattr(env.state, f)[new_idx].copy())
            reorder(new_idx)
        actions = np.zeros((b, a), dtype=np.int64)
        if proposer is not None:
            actions[:, ~env.is_seeker] = proposer.act(env, rng)
        elif hider is None:
            actions[:, ~env.is_seeker] = rng.integers(0, env.n_actions, size=(b, cfg.n_hiders))
        else:
            with torch.no_grad():
                g, v = team_obs(obs, ~env.is_seeker)
                logits, _, hs = hider(g[None], v[None], hs)
                probs = (logits[0] / tau).softmax(-1)
                actions[:, ~env.is_seeker] = torch.multinomial(probs, 1)[:, 0].numpy().reshape(b, nh)
        hist[:, t] = actions[:, ~env.is_seeker]
        obs = env.step(actions)[0]
        if tt:
            idx, d = transpose(env, np.arange(b)[:, None], tables, k, rng)
            n_dup += d
            if d:
                reorder(idx[:, 0])
    closed = cut_off(env, only_locked=False)
    sheltered = cut_off(env, only_locked=True)
    # 同じ最終状態の重複を数えるため、状態のハッシュも残す。
    s = env.state
    flat = np.concatenate(
        [s.pos.reshape(b, -1), s.box_pos.reshape(b, -1), s.box_locked.astype(np.int64)], axis=1
    )
    state_hash = np.array([hash(r.tobytes()) for r in flat], dtype=np.int64)
    distinct = sum(len(tb) for tb in tables)
    return dict(closed0=closed0, closed=closed, sheltered=sheltered, state_hash=state_hash,
                n_dup=n_dup, distinct=distinct, actions=hist,
                box_key=np.array(cell_keys(env, "box"), dtype=np.int64),
                final_pos=s.pos.astype(np.int8), final_box_pos=s.box_pos.astype(np.int8),
                final_box_locked=s.box_locked.copy(),
                **{f"start_{f}": v for f, v in starts.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--method", choices=("random", "box", "box_hider", "random_tt", "box_tt"), required=True)
    p.add_argument("--maps", type=int, default=1024)
    p.add_argument("--chunk-maps", type=int, default=32)
    p.add_argument("--cands", type=int, default=64)
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--out", required=True)
    p.add_argument("--policy", action="store_true", help="候補を隠れる側の方策で作る")
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--skill", help="skill VAE (skill_vae.pt) で候補を作る")
    p.add_argument("--skill-tau", type=float, default=1.0, help="事前分布から z を引く温度")
    p.add_argument("--p-primitive", type=float, default=0.0, help="ランダムな1歩に置き換える確率")
    p.add_argument("--device", default="cpu")
    p.add_argument("--train-maps", action="store_true", help="学習用の地図（seed 0）で探す")
    p.add_argument("--part", type=int, default=0, help="chunk を parts 個に分けたうちの part 番目だけを走らせる")
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--seed-offset", type=int, default=0, help="開始状態を変えるための seed のずらし")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    hider = None
    if args.policy:
        from pipeline import load
        torch.manual_seed(0)
        _, _, hider = load(args.run, "cpu")
    cfg = EnvConfig(**load_checkpoint(Path(args.run) / "checkpoint.pt", "cpu")["env_cfg"])
    # 評価は評価用の地図で。ループでアーカイブを作るときは学習用の地図（seed 0）で探す。
    pool = MapPool.generate(cfg, 1000, seed=0 if args.train_maps else EVAL_MAP_SEED)
    proposer = None
    if args.skill:
        from wam_hide_and_seek.skills import SkillProposer, SkillVAE

        model = SkillVAE.load(args.skill, args.device).eval()
        proposer = SkillProposer(model, model.horizon, args.skill_tau, p_primitive=args.p_primitive)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for c in range(-(-args.maps // args.chunk_maps)):
        f = out / f"chunk{c:03d}.npz"
        if f.exists() or c % args.parts != args.part:
            continue
        t0 = time.time()
        # 地図と開始状態は方法によらず同じ（seed は塊の番号だけで決まる）。
        if hider is not None or proposer is not None:
            torch.manual_seed(100 + c + args.seed_offset)
        res = run_chunk(cfg, pool, args.chunk_maps, args.cands, args.method,
                        100 + c + args.seed_offset, args.every,
                        hider, args.tau, proposer)
        np.savez(f, **res)
        print(f"chunk {c}: {time.time() - t0:.1f}s new both closed "
              f"{((res['closed'] == 2) & (res['closed0'] < 2)).sum()}", flush=True)


if __name__ == "__main__":
    main()
