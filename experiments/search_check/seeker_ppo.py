"""プランナーの隠れ方に合わせて、鬼の方策を PPO で学習し直す（案C の1ラウンド目）。

demo_ppo.py（6d）の、学習する側を鬼に入れ替えたもの。
各反復で、環境の一部（--demo-frac）はプランナーが選んだ準備（score_select.py の picks と、
その元の探索 branch_check --train-maps の出力）の開始状態から始め、隠れる側は準備の32歩を
すべてその手順どおりに動く。準備のあとの隠れる側は 2.5 億の方策（固定）。残りの環境は普通の開始。
鬼の準備中の行動は効果がないので、PPO の損失からは除く（ppo/rollout.py の自己対戦と同じ扱い）。
`ppo/` のコードは変えず、Rollout・compute_gae・ppo_update をそのまま使う。

使い方: python seeker_ppo.py --search SEARCH_DIR --picks PICKS.npz --out OUT [--device cuda]
"""

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
import torch

from pipeline import load
from search_check import FIELDS
from wam_hide_and_seek.envs import BoxStatsEnv, MapPool
from wam_hide_and_seek.evaluation import EVAL_MAP_SEED, play_match
from wam_hide_and_seek.ppo import PPOConfig, Rollout, compute_gae, load_checkpoint, ppo_update
from wam_hide_and_seek.ppo.rollout import team_obs

TRAIN_MAP_SEED = 0


def load_plans(search, picks, top_k):
    """picks（chunk, row）のうち、地図ごとに得点の上位 top_k 本の開始状態と準備の行動列を集める。"""
    p = dict(np.load(picks))
    keep = np.concatenate([np.flatnonzero(p["map"] == m)[np.argsort(-p["score"][p["map"] == m],
                                                                       kind="stable")[:top_k]]
                           for m in np.unique(p["map"])])
    p = {k: v[keep] for k, v in p.items()}
    files = sorted(Path(search).glob("chunk*.npz"))
    starts, actions = {f: [] for f in FIELDS}, []
    for ci in np.unique(p["chunk"]):
        z = np.load(files[ci])
        k = len(z["actions"]) // len(z["start_t"])
        rows = p["row"][p["chunk"] == ci]
        for f in FIELDS:
            starts[f].append(z[f"start_{f}"][rows // k])
        actions.append(z["actions"][rows].astype(np.int64))
    return {f: np.concatenate(v) for f, v in starts.items()}, np.concatenate(actions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="output/aiexp_team/"
                   "rooms14_box6_prep32_big_g998_view10c135_2v2_seed0_250M")
    p.add_argument("--search", required=True)
    p.add_argument("--picks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init", help="鬼の方策をこの seeker_*.pt から始める（続きから学習する）")
    p.add_argument("--top-k", type=int, default=2, help="地図ごとに使う手順の数（得点の上位）")
    p.add_argument("--demo-frac", type=float, default=0.5)
    p.add_argument("--steps", type=float, default=20e6, help="環境ステップ数")
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=20, help="反復ごと")
    p.add_argument("--eval-episodes", type=int, default=1024)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a", encoding="utf-8")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    env_cfg, seeker, hider = load(args.run, dev)
    ckpt_cfg = load_checkpoint(Path(args.run) / "checkpoint.pt", "cpu")["cfg"]
    cfg = PPOConfig(**ckpt_cfg | {"num_envs": args.num_envs, "learning_rate": args.lr})
    if args.init:
        seeker.load_state_dict(torch.load(args.init, map_location=dev))
    seeker.train()
    opt = torch.optim.Adam(seeker.parameters(), lr=args.lr)
    plan_starts, plan_actions = load_plans(args.search, args.picks, args.top_k)
    n_demo_envs = int(round(args.demo_frac * args.num_envs))
    say(f"プランナーの手順 {len(plan_actions)} 本、そこから始める環境 {n_demo_envs} / {args.num_envs}、"
        f"設定 {dataclasses.asdict(cfg)}")

    env = BoxStatsEnv(env_cfg, args.num_envs,
                      map_pool=MapPool.generate(env_cfg, 1000, seed=TRAIN_MAP_SEED), seed=args.seed)
    eval_pool = MapPool.generate(env_cfg, 1000, seed=EVAL_MAP_SEED)
    team = env.is_seeker
    ns, prep, T = env_cfg.n_seekers, env_cfg.prep_steps, env_cfg.max_steps
    N = args.num_envs * ns
    iterations = int(args.steps // (args.num_envs * T))

    def evaluate(it):
        seeker.eval()
        r = play_match(seeker, hider, env_cfg, eval_pool, episodes=args.eval_episodes, seed=0,
                       device=dev)
        seeker.train()
        say(f"[評価 {it} 反復 / {it * args.num_envs * T / 1e6:.1f}M] 普通の隠れる側に対して"
            f" 見つける割合 {r.seen_rate * 100:.1f}% (±{r.return_stderr / 96 * 100:.1f})")
        torch.save(seeker.state_dict(), out / f"seeker_{it:04d}.pt")

    evaluate(0)
    for it in range(1, iterations + 1):
        t0 = time.time()
        obs, _ = env.reset()
        forced = np.zeros((args.num_envs, prep, env_cfg.n_hiders), dtype=np.int64)
        planned = np.zeros(args.num_envs, dtype=bool)
        if n_demo_envs:
            pick = rng.integers(0, len(plan_actions), size=n_demo_envs)
            for f in FIELDS:
                getattr(env.state, f)[:n_demo_envs] = plan_starts[f][pick]
            forced[:n_demo_envs] = plan_actions[pick]
            planned[:n_demo_envs] = True
            obs, _ = env._observe()
        roll = Rollout.empty(T, N, env.grid_shape, env.vector_size, dev)
        ss = seeker.initial_state(N, dev)
        hs = hider.initial_state(args.num_envs * env_cfg.n_hiders, dev)
        with torch.no_grad():
            for t in range(T):
                grid, vector = team_obs(obs, team, dev)
                logits, values, ss = seeker(grid[None], vector[None], ss)
                dist = torch.distributions.Categorical(logits=logits[0])
                action = dist.sample()
                gh, vh = team_obs(obs, ~team, dev)
                lo, _, hs = hider(gh[None], vh[None], hs)
                a_h = torch.distributions.Categorical(logits=lo[0]).sample()
                a_h = a_h.reshape(args.num_envs, -1).cpu().numpy()
                if t < prep:
                    a_h[planned] = forced[planned, t]
                actions = np.zeros((args.num_envs, env.n_agents), dtype=np.int64)
                actions[:, team] = action.reshape(args.num_envs, -1).cpu().numpy()
                actions[:, ~team] = a_h
                roll.grid[t], roll.vector[t] = grid, vector
                roll.actions[t], roll.log_probs[t] = action, dist.log_prob(action)
                roll.values[t] = values[0]
                obs, rewards, term, trunc, _ = env.step(actions)
                roll.rewards[t] = torch.from_numpy(rewards[:, team].reshape(-1))
                roll.dones[t] = torch.from_numpy((term | trunc)[:, team].reshape(-1))
                roll.active[t] = t >= prep  # 準備中の鬼の行動は効果がない
        adv, ret = compute_gae(roll.rewards * cfg.reward_scale, roll.values, roll.dones,
                               torch.zeros_like(roll.values[-1]), cfg.gamma, cfg.gae_lambda)
        metrics = ppo_update(seeker, opt, roll, adv, ret, cfg)
        returns = roll.rewards.sum(0).reshape(args.num_envs, ns)[:, 0].cpu().numpy()
        normal = returns[n_demo_envs:].mean()
        demo = returns[:n_demo_envs].mean() if n_demo_envs else float("nan")
        stats = env.episode_stats
        say(f"it {it}/{iterations} {time.time() - t0:.1f}s 鬼の得点 普通 {normal:+.1f} プランナー {demo:+.1f}"
            f" | プランナーの開始で sheltered_prep {stats['sheltered_prep'][:n_demo_envs].mean() * 100:.2f}%"
            f" | kl {metrics['approx_kl']:.4f} ent {metrics['entropy']:.3f}")
        if it % args.eval_every == 0 or it == iterations:
            evaluate(it)


if __name__ == "__main__":
    main()
