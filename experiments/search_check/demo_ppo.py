"""手本の途中から PPO で遊ぶ（Go-Explore の後半、Salimans & Chen 2018 の考え方）。

隠れる側の方策（2.5億の普通の2対2）だけを、固定した鬼（同じ run）を相手に PPO で学習し直す。
各反復で、環境の一部（--demo-frac）は手本の開始状態から始め、隠れる側の行動を最初の L 歩だけ
手本どおりに進める（L は 0〜準備の歩数から一様に選ぶ）。その L 歩は方策の行動ではないので
PPO の方策の損失からは除く（Rollout.active = False）。残りは普通の開始状態から始める。
--demo-frac 0 にすると、同じ条件で手本を使わない比べる相手になる。

手本は pipeline.py の search / select の結果で、選んだ行動列が元の方策より得点が良かった地図だけ
（遊び直しの得点 fresh_*.npy があればそれで判断）。閉じこもりかどうかは使わない。
`ppo/` のコードは変えず、Rollout・compute_gae・ppo_update をそのまま使う。
"""

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
import torch

from pipeline import load, load_search
from search_check import FIELDS
from wam_hide_and_seek.envs import BoxStatsEnv, MapPool
from wam_hide_and_seek.evaluation import EVAL_MAP_SEED, play_match
from wam_hide_and_seek.ppo import PPOConfig, Rollout, compute_gae, load_checkpoint, ppo_update
from wam_hide_and_seek.ppo.rollout import team_obs

TRAIN_MAP_SEED = 0


def load_demos(pipe_dir):
    starts, actions = {f: [] for f in FIELDS}, []
    for path in sorted((pipe_dir / "select").glob("chunk*.npz")):
        sel = np.load(path)
        z, st = load_search(pipe_dir / "search" / path.name)
        fresh = path.parent / f"fresh_{path.stem}.npy"
        value = np.load(fresh) if fresh.exists() else sel["mean"][sel["pick"]]
        good = np.flatnonzero(value > sel["base"])
        for f in FIELDS:
            starts[f].append(st[f][good])
        actions.append(z["actions"][sel["pick"][good]])
    return {f: np.concatenate(v) for f, v in starts.items()}, np.concatenate(actions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="output/aiexp_team/"
                   "rooms14_box6_prep32_big_g998_view10c135_2v2_seed0_250M")
    p.add_argument("--pipe", required=True, help="pipeline.py の --out")
    p.add_argument("--out", required=True)
    p.add_argument("--demo-frac", type=float, default=0.5)
    p.add_argument("--steps", type=float, default=20e6, help="隠れる側の環境ステップ数")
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
    hider.train()
    opt = torch.optim.Adam(hider.parameters(), lr=args.lr)
    demo_starts, demo_actions = load_demos(Path(args.pipe))
    n_demo_envs = int(round(args.demo_frac * args.num_envs))
    say(f"手本 {len(demo_actions)} 本、手本から始める環境 {n_demo_envs} / {args.num_envs}、"
        f"設定 {dataclasses.asdict(cfg)}")

    env = BoxStatsEnv(env_cfg, args.num_envs, map_pool=MapPool.generate(env_cfg, 1000, seed=TRAIN_MAP_SEED), seed=args.seed)
    eval_pool = MapPool.generate(env_cfg, 1000, seed=EVAL_MAP_SEED)
    team = ~env.is_seeker
    nh, prep, T = env_cfg.n_hiders, env_cfg.prep_steps, env_cfg.max_steps
    N = args.num_envs * nh
    iterations = int(args.steps // (args.num_envs * T))

    def evaluate(it):
        hider.eval()
        r = play_match(seeker, hider, env_cfg, eval_pool, episodes=args.eval_episodes, seed=0,
                       device=dev)
        hider.train()
        st = r.box_stats
        say(f"[評価 {it} 反復 / {it * args.num_envs * T / 1e6:.1f}M] 見つかる割合 "
            f"{r.seen_rate * 100:.1f}% (±{r.return_stderr / 96 * 100:.1f}) closed_prep "
            f"{st['closed_prep'] * 100:.2f}% sheltered_prep {st['sheltered_prep'] * 100:.2f}% "
            f"sheltered_end {st['sheltered_end'] * 100:.2f}% 運搬 {st['hider_carry']:.2f} "
            f"固定(準備) {st['locked_prep']:.2f}")
        torch.save(hider.state_dict(), out / f"hider_{it:04d}.pt")

    evaluate(0)
    for it in range(1, iterations + 1):
        t0 = time.time()
        obs, _ = env.reset()
        prefix = np.zeros(args.num_envs, dtype=np.int64)
        forced = np.zeros((args.num_envs, prep, nh), dtype=np.int64)
        if n_demo_envs:
            pick = rng.integers(0, len(demo_actions), size=n_demo_envs)
            for f in FIELDS:
                getattr(env.state, f)[:n_demo_envs] = demo_starts[f][pick]
            prefix[:n_demo_envs] = rng.integers(0, prep + 1, size=n_demo_envs)
            forced[:n_demo_envs] = demo_actions[pick]
            obs, _ = env._observe()
        roll = Rollout.empty(T, N, env.grid_shape, env.vector_size, dev)
        hs = hider.initial_state(N, dev)
        ss = seeker.initial_state(args.num_envs * env_cfg.n_seekers, dev)
        with torch.no_grad():
            for t in range(T):
                grid, vector = team_obs(obs, team, dev)
                logits, values, hs = hider(grid[None], vector[None], hs)
                dist = torch.distributions.Categorical(logits=logits[0])
                action = dist.sample()
                is_forced = np.repeat(t < prefix, nh)  # (N,)
                if t < prep and is_forced.any():
                    action[torch.from_numpy(is_forced).to(dev)] = torch.from_numpy(
                        forced[:, t].reshape(-1)[is_forced]).to(dev)
                gs, vs = team_obs(obs, ~team, dev)
                lo, _, ss = seeker(gs[None], vs[None], ss)
                a_s = torch.distributions.Categorical(logits=lo[0]).sample()
                actions = np.zeros((args.num_envs, env.n_agents), dtype=np.int64)
                actions[:, team] = action.reshape(args.num_envs, -1).cpu().numpy()
                actions[:, ~team] = a_s.reshape(args.num_envs, -1).cpu().numpy()
                roll.grid[t], roll.vector[t] = grid, vector
                roll.actions[t], roll.log_probs[t] = action, dist.log_prob(action)
                roll.values[t] = values[0]
                obs, rewards, term, trunc, _ = env.step(actions)
                roll.rewards[t] = torch.from_numpy(rewards[:, team].reshape(-1))
                roll.dones[t] = torch.from_numpy((term | trunc)[:, team].reshape(-1))
                roll.active[t] = torch.from_numpy(~is_forced)
        adv, ret = compute_gae(roll.rewards * cfg.reward_scale, roll.values, roll.dones,
                               torch.zeros_like(roll.values[-1]), cfg.gamma, cfg.gae_lambda)
        metrics = ppo_update(hider, opt, roll, adv, ret, cfg)
        returns = roll.rewards.sum(0).reshape(args.num_envs, nh)[:, 0].cpu().numpy()
        normal = returns[n_demo_envs:].mean()
        demo = returns[:n_demo_envs].mean() if n_demo_envs else float("nan")
        stats = env.episode_stats
        say(f"it {it}/{iterations} {time.time() - t0:.1f}s 得点 普通 {normal:+.1f} 手本 {demo:+.1f}"
            f" | 普通の開始で closed_prep {stats['closed_prep'][n_demo_envs:].mean() * 100:.2f}%"
            f" 運搬 {stats['hider_carry'][n_demo_envs:].mean():.2f}"
            f" | kl {metrics['approx_kl']:.4f} ent {metrics['entropy']:.3f}")
        if it % args.eval_every == 0 or it == iterations:
            evaluate(it)


if __name__ == "__main__":
    main()
