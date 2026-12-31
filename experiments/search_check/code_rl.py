"""案B: VAE の符号を選ぶ部分を、想像の試合の得点で強化する（SPiRL 型）。

- 方策は、VAE の事前分布（盤面全体 → 125 の符号）のコピーから始める。復号器と、追いかけっこの方策（2.5億の
  鬼と隠れる側）は固定。隠れる側は1人4回、別々に符号を選ぶ（VAE と同じ）。
- 1回の更新: 学習用の M 地図で K 本ずつ、世界モデルの中で最後まで遊ぶ。利点 = 得点 − 同じ地図のほかの K−1 本の平均。
  PPO の切り詰めた損失 + alpha × KL(方策 || 事前分布)。報酬は得点だけで、箱や閉じこもりは使わない。
- --critic を付けると、区切りの盤面（0・8・16・24・32歩）から最後の得点を予測する価値を学び、どの区間の選択が
  効いたかを分ける。利点 = λ収益 − その盤面の価値（0歩目だけは、同じ地図のほかの K−1 本の λ収益の平均）。
- --best-of N を付けると、目標を「平均の得点」から「N 本引いて最良を選んだときの得点」に変える。各地図の K 本を計画と
  同じ配り方で採点し、手順ごとの重みを best_of_adv で決める。計画（意思決定時プランニング）を学習の中に入れる形。
- 途中の様子は、学習に使わない地図（評価用の地図の集まりの、別の開始状態）で1本だけ引いた得点で見る。

使い方: python code_rl.py train OUT_DIR [--hours 8] …      （同じコマンドで続きから）
        python code_rl.py one OUT_DIR ACTOR.pt|none        本物の環境で、1本だけ引いたときの得点（256地図×21回）
        python code_rl.py probe OUT.npz ACTOR.pt [--maps 128] [--iters 8]   学習の信号と運による揺れの大きさ（方策は動かさない）
        python code_rl.py plan OUT_DIR ACTOR.pt|none       世界モデルで64本から選んだときの得点（planner_wm と同じ）
"""
import argparse
import copy
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["train", "one", "plan", "probe"])
ap.add_argument("out")
ap.add_argument("actor", nargs="?")
ap.add_argument("--skill", default="loop8s.pt")
ap.add_argument("--wm", default="dyna/wm/world_model.pt")
ap.add_argument("--starts", default="branch/loop8s")
ap.add_argument("--run", required=True)
ap.add_argument("--maps", type=int, default=256)
ap.add_argument("--k", type=int, default=16)
ap.add_argument("--alpha", type=float, default=0.1)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--minibatch", type=int, default=4096)
ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--iters", type=int, default=100000)
ap.add_argument("--hours", type=float, default=8.0)
ap.add_argument("--eval-every", type=int, default=20)
ap.add_argument("--device", default="cuda")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--watch", type=int, default=256, help="見張り用の地図の数")
ap.add_argument("--net", choices=["vae", "big"], default="vae", help="big: 盤面を縮めない CNN を足す")
ap.add_argument("--critic", action="store_true")
ap.add_argument("--lam", type=float, default=0.5)
ap.add_argument("--warmup", type=int, default=20, help="価値だけを学ぶ更新の回数")
ap.add_argument("--best-of", type=int, default=0, help="N 本から最良を選んだときの得点を目標にする（0: 平均の得点）")
ap.add_argument("--init", help="学習済みの方策から始める（制約の相手は VAE の事前分布のまま）")
ap.add_argument("--plan-watch", type=int, default=128, help="--best-of のとき、計画の得点を見張る地図の数")
ap.add_argument("--pos", type=float, default=0.0, help="位置の復元の損失（train_vae_pos.py と同じもの）の重み。0 なら足さない")
ap.add_argument("--pos-head", help="VAE の学習（train_vae_pos.py）の last.pt。位置を当てる部分をここから引き継ぐ")
SCALE = 24.0
LUCK = 2.0  # 1試合の運の分散 / 手順の違いの分散（rl_spread.py: 13.5² / 9.6²）


def best_of_adv(q, n):
    """q: (地図, K本) の得点。n 本を無作為に取って最良を選ぶときの得点を、上げる向きの重み。

    手順 i の重み = n × 平均[ i を含む n 本の最良 − i を抜いた n−1 本の最良 ]。n = 1 なら、ほかの平均との差。
    """
    k = q.shape[1]
    if n == 1:
        return (q - q.mean(1, keepdim=True)) * k / (k - 1)
    r, order = q.sort(1, descending=True)
    p = torch.tensor([math.comb(k - 1 - j, n - 2) / math.comb(k - 1, n - 1) for j in range(k)], dtype=q.dtype, device=q.device)
    after = lambda x: x.flip(1).cumsum(1).flip(1) - x  # noqa: E731  自分より下の順位の合計
    w = n * (r * after(p.expand_as(r)) - after(p * r))
    return torch.zeros_like(q).scatter_(1, order, w)


class Actor(nn.Module):
    """VAE の事前分布と同じ形。復号器と入口を共有しているので、入口ごと写す。"""

    def __init__(self, vae, big=False):
        super().__init__()
        self.encoder, self.head = copy.deepcopy(vae.encoder), copy.deepcopy(vae.prior_head)
        self.extra = Extra(vae.config["n_channels"], vae.config["vector_size"], vae.n_codes) if big else None

    def forward(self, grid, vec):
        out = self.head(torch.cat([self.encoder(grid), vec], -1)).float()
        return out if self.extra is None else out + self.extra(grid, vec).float()


def position_loss(head, x, grid):
    """入口の出力 x から、味方と箱のマスを当てる損失と、当たった割合（train_vae_pos.py の position と同じ）。"""
    out = head(x)
    mate, box = grid[:, 2].flatten(1).argmax(1), grid[:, 4:6].sum(1).flatten(1).float()
    top = torch.zeros_like(box).scatter(1, out[:, 256:].topk(int(box.sum(1).max()), 1).indices, 1.0)
    loss = nn.functional.cross_entropy(out[:, :256], mate) + 20 * nn.functional.binary_cross_entropy_with_logits(out[:, 256:], box)
    return loss, (out[:, :256].argmax(1) == mate).float().mean(), ((top * box).sum(1) / box.sum(1)).mean()


class Extra(nn.Module):
    """盤面を縮めない CNN。事前分布の出力に足す。最後の層が 0 から始まるので、最初は事前分布と同じ。"""

    def __init__(self, channels, vector, n_out, width=64, blocks=4, hidden=256):
        super().__init__()
        self.stem = nn.Conv2d(channels, width, 3, 1, 1)
        self.blocks = nn.ModuleList(nn.Sequential(nn.ReLU(), nn.Conv2d(width, width, 3, 1, 1), nn.ReLU(),
                                                  nn.Conv2d(width, width, 3, 1, 1)) for _ in range(blocks))
        self.reduce = nn.Conv2d(width, 8, 1)
        self.out = nn.Sequential(nn.Linear(2 * width + 8 * 256 + vector, hidden), nn.ReLU(), nn.Linear(hidden, n_out))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, grid, vec):  # grid の1枚目が自分、2枚目が味方の位置
        x = self.stem(grid.float())
        for b in self.blocks:
            x = x + b(x)
        x = x.relu()
        at = [(x * grid[:, i : i + 1]).sum((2, 3)) for i in (1, 2)]  # 自分と味方のマスの特徴
        return self.out(torch.cat([*at, self.reduce(x).relu().flatten(1), vec], -1))


def load_actor(vae, path, dev):
    sd = torch.load(path, map_location=dev, weights_only=True)["actor"]
    actor = Actor(vae, any(k.startswith("extra.") for k in sd)).to(dev)
    actor.load_state_dict(sd)
    return actor


class Critic(nn.Module):
    """区切りの盤面（隠れる側2人それぞれから見た盤面全体）から、最後の得点（÷SCALE）を予測する。"""

    def __init__(self, channels, vector, width=64, hidden=256):
        super().__init__()
        self.stem = nn.Conv2d(channels, width, 3, 1, 1)
        self.blocks = nn.ModuleList(nn.Sequential(nn.ReLU(), nn.Conv2d(width, width, 3, 1, 1), nn.ReLU(),
                                                  nn.Conv2d(width, width, 3, 1, 1)) for _ in range(3))
        self.down = nn.Sequential(nn.ReLU(), nn.Conv2d(width, 32, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.LazyLinear(hidden))
        self.head = nn.Sequential(nn.Linear(hidden + vector, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, grid, vec):  # (B, 2人, …) → (B,)
        x = self.stem(grid.flatten(0, 1).float())
        for b in self.blocks:
            x = x + b(x)
        x = torch.cat([self.down(x).view(*vec.shape[:2], -1), vec], -1)
        return self.head(x).mean(1)[:, 0].float()


def lam_adv(score, value, lam):
    """score (M, K)、value (5, M, K) → λ収益と利点 (4, M, K)。どちらも SCALE で割った単位。"""
    K = score.shape[1]
    ret, back = score, []
    for t in range(4, 0, -1):  # 区間 t-1 の終わりの盤面 t の価値と、その先の λ収益を混ぜる
        ret = (1 - lam) * value[t] + lam * ret
        back.append(ret)
    ret = torch.stack(back[::-1])
    adv = ret - value[:4]
    adv[0] = (ret[0] - ret[0].mean(1, keepdim=True)) * K / (K - 1)
    return adv


def main():
    a = ap.parse_args()
    argv, sys.argv = sys.argv, ["x"]
    import il_check as il
    import pipeline as pl
    import planner_wm as pw

    out = Path(a.out)
    (out.parent if a.cmd == "probe" else out).mkdir(parents=True, exist_ok=True)
    if a.cmd in ("one", "plan"):
        load = pw.SkillVAE.load

        def patched(path, dev="cpu"):  # 事前分布だけを、学習した方策に差し替える
            vae = load(path, dev)
            if a.actor and a.actor != "none":
                vae.prior = load_actor(vae, a.actor, dev).eval().forward
            return vae

        pw.SkillVAE.load = patched
        if a.cmd == "one":
            il.evaluate(il.p.parse_args(["eval", str(out), "--starts", a.starts, "--skill", a.skill, "--device", a.device,
                                         "--threads", "1", "--run", a.run]))
        else:
            sys.argv = ["planner_wm", str(out), f"plan={a.run}:wm", "--skill", a.skill, "--starts", a.starts, "--wm", a.wm,
                        "--device", a.device, "--batch", "4096", "--threads", "1", "--run", a.run]
            pw.main()
        return

    from wam_hide_and_seek.envs import VecHideAndSeek

    torch.set_num_threads(1)
    dev = a.device
    cfg, seeker, hider = pl.load(a.run, dev)
    S, A, nh, T0 = cfg.n_seekers, cfg.n_agents, cfg.n_hiders, cfg.prep_steps
    vae = pw.SkillVAE.load(a.skill, dev).eval().requires_grad_(False)
    prior = Actor(vae).eval()
    torch.manual_seed(a.seed)
    actor = Actor(vae, a.net == "big").to(dev).requires_grad_(True)
    wm = pw.load_wm(a.wm, cfg, dev)
    opt = torch.optim.Adam(actor.parameters(), lr=a.lr, eps=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    H, amp = vae.horizon, torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")

    def boards(env):
        env.reset()
        return pw.BoardState.from_env(env, dev), torch.as_tensor(np.array(env.state.box_shape), device=dev)

    @torch.no_grad()
    def play(state, shape, k, policy, snap=None):
        """1地図 k 本ずつ、準備は policy が選ぶ符号で、そのあとは方策どうしで最後まで遊ぶ。"""
        rep = lambda x: x.repeat_interleave(k, 0)  # noqa: E731
        state = pw.BoardState(**{f.name: rep(getattr(state, f.name)) for f in dataclasses.fields(state)})
        shape, n = rep(shape), len(state.t)
        ms, mh = seeker.initial_state(n * S, dev), hider.initial_state(n * nh, dev)
        score, mem, end = torch.zeros(n, device=dev), [], None
        grid, vec, _ = pw.observe(state, wm.visible(state), cfg)
        for t in range(cfg.max_steps):
            with amp:
                ls, _, ms = seeker(grid[:, :S].flatten(0, 1)[None], vec[:, :S].flatten(0, 1)[None], ms)
                lh, _, mh = hider(grid[:, S:].flatten(0, 1)[None], vec[:, S:].flatten(0, 1)[None], mh)
            act = torch.cat([torch.multinomial(x[0].float().softmax(-1), 1).view(n, -1) for x in (ls, lh)], 1)
            if t < T0 or (t == T0 and a.critic):
                held = pw.held_index(state)
                views = [pw.render(cfg, state.walls, state.pos, state.facing, state.box_pos, shape, state.box_locked, held,
                                   state.t, torch.full((n,), S + j, device=dev)) for j in range(nh)]
                g, v = (torch.stack(x, 1).flatten(0, 1) for x in zip(*views, strict=True))
                if t == T0:
                    end = g, v
                elif t % H == 0:
                    logp = policy(g, v).log_softmax(-1)
                    c = torch.multinomial(logp.exp(), 1)
                    mem.append((g, v, c[:, 0], logp.gather(1, c)[:, 0]))
                    z = vae.code_vector(c[:, 0]).to(g)
                if t < T0:
                    act[:, S:] = torch.multinomial(vae.decode(g, v, z).float().softmax(-1), 1).view(n, nh)
            with amp:
                state = wm.step(state, act)
                seen = wm.visible(state)
            grid, vec, found = pw.observe(state, seen, cfg)
            if t >= T0:
                score += torch.where(found, -1.0, 1.0)
            elif t == T0 - 1 and snap is not None:  # 追いかけっこの始まり（同じ手順を遊び直すため）
                snap.update(state=state, ms=ms, mh=mh, grid=grid, vec=vec)
        return score.view(-1, k), [torch.stack(x) for x in zip(*mem)], end  # (4, n*nh, …)

    @torch.no_grad()
    def chase(snap, idx):
        """手順 idx の追いかけっこだけを、新しい乱数で遊び直した得点。"""
        n = len(idx)
        pick = lambda m, a: m.view(m.shape[0], -1, a, *m.shape[2:])[:, idx].flatten(1, 2)  # noqa: E731
        state = pw.BoardState(**{f.name: getattr(snap["state"], f.name)[idx] for f in dataclasses.fields(snap["state"])})
        ms, mh, grid, vec, score = pick(snap["ms"], S), pick(snap["mh"], nh), snap["grid"][idx], snap["vec"][idx], torch.zeros(n, device=dev)
        for _ in range(T0, cfg.max_steps):
            with amp:
                ls, _, ms = seeker(grid[:, :S].flatten(0, 1)[None], vec[:, :S].flatten(0, 1)[None], ms)
                lh, _, mh = hider(grid[:, S:].flatten(0, 1)[None], vec[:, S:].flatten(0, 1)[None], mh)
            act = torch.cat([torch.multinomial(x[0].float().softmax(-1), 1).view(n, -1) for x in (ls, lh)], 1)
            with amp:
                state = wm.step(state, act)
                seen = wm.visible(state)
            grid, vec, found = pw.observe(state, seen, cfg)
            score += torch.where(found, -1.0, 1.0)
        return score

    @torch.no_grad()
    def tournament(state, shape, k, policy):
        """計画と同じ配り方（全部1回 → 上位 k/4 に+4回 → 上位 k/16 に+16回）で採点する。"""
        snap = {}
        first, mem, end = play(state, shape, k, policy, snap)
        m, tot, cnt = len(first), first.clone(), torch.ones_like(first)
        base = torch.arange(m, device=dev)[:, None] * k
        for size, reps in ((k // 4, 4), (k // 16, 16)):
            rank = (tot / cnt + torch.rand_like(tot) * 1e-3).masked_fill(cnt < cnt.max(), -1e9)  # 前の段で残ったものから
            top = rank.topk(size, 1).indices
            s = chase(snap, (base + top).flatten().repeat_interleave(reps)).view(m, size, reps).sum(2)
            tot.scatter_add_(1, top, s)
            cnt.scatter_add_(1, top, torch.full_like(s, reps))
        mean = first.mean(1, keepdim=True)
        q = mean + cnt / (cnt + LUCK) * (tot / cnt - mean)  # 試合数の少ないものほど、地図の平均に寄せる
        best = (tot / cnt).masked_fill(cnt < cnt.max(), -1e9).argmax(1)
        return first, q, best, mem, end, snap

    train_env = VecHideAndSeek(cfg, a.maps, map_pool=pl.MapPool.generate(cfg, 1000, seed=pl.TRAIN_MAP_SEED), seed=a.seed + 77)
    watch = boards(VecHideAndSeek(cfg, a.watch, map_pool=pl.MapPool.generate(cfg, 1000, seed=pl.EVAL_MAP_SEED), seed=4242))
    if a.cmd == "probe":
        actor = load_actor(vae, a.actor, dev).requires_grad_(True)
        torch.manual_seed(a.seed + 5)
        flat = lambda loss: torch.cat([x.flatten() for x in torch.autograd.grad(loss, list(actor.parameters()))]).cpu().numpy()  # noqa: E731
        pg, kg = [], []
        if a.best_of:
            sizes = [1, 4, 16, 64]
            for i in range(a.iters):
                first, q, _, (g, v, c, _), _, snap = tournament(*boards(train_env), a.k, actor)
                if i == 0:  # 途中から遊び直した得点が、最初から遊んだ得点と合うか
                    again = chase(snap, torch.arange(first.numel(), device=dev).repeat_interleave(2)).view(*first.shape, 2)
                    d = lambda x: (x - x.mean(1, keepdim=True)).flatten()  # noqa: E731
                    cor = lambda x, y: (torch.dot(d(x), d(y)) / d(x).norm() / d(y).norm()).item()  # noqa: E731
                    print(f"最初から {first.mean():.2f} 途中から {again.mean():.2f}（散らばり {first.std(1).mean():.1f} / {again[..., 0].std(1).mean():.1f}） "
                          f"同じ手順の得点の相関 最初と途中 {cor(first, again[..., 0]):.3f} 途中どうし {cor(again[..., 0], again[..., 1]):.3f}", flush=True)
                g, v, c = (x.flatten(0, 1) for x in (g, v, c))
                row = []
                for n in sizes:
                    w = best_of_adv(q / SCALE, n)
                    w = (w - w.mean(1, keepdim=True)).flatten().repeat_interleave(nh).repeat(4)
                    lp = actor(g, v).log_softmax(-1).gather(1, c[:, None])[:, 0]
                    row.append(flat(-(w * lp).mean()))
                pg.append(np.stack(row))
                np.savez(out, pg=np.stack(pg), sizes=sizes, maps=a.maps)
                print(i, flush=True)
            return
        for _ in range(a.iters):
            score, (g, v, c, _), _ = play(*boards(train_env), a.k, actor)
            r = score / SCALE
            adv = ((r - r.mean(1, keepdim=True)) * a.k / (a.k - 1)).flatten().repeat_interleave(nh).expand(len(g), -1).flatten()
            g, v, c = (x.flatten(0, 1) for x in (g, v, c))
            lp = actor(g, v).log_softmax(-1)
            with torch.no_grad():
                lp0 = prior(g, v).log_softmax(-1)
            pg.append(flat(-(adv * lp.gather(1, c[:, None])[:, 0]).mean()))
            lp = actor(g, v).log_softmax(-1)
            kg.append(flat((lp.exp() * (lp - lp0)).sum(-1).mean()))
        np.savez(out, pg=np.stack(pg), kg=np.stack(kg), games=score.numel(), alpha=a.alpha)
        return
    critic = None
    if a.critic:
        with torch.no_grad():
            f = watch[0]
            critic = Critic(vae.config["n_channels"], vae.config["vector_size"]).to(dev)
            critic(torch.zeros(1, 2, vae.config["n_channels"], *f.walls.shape[1:], device=dev),
                   torch.zeros(1, 2, vae.config["vector_size"], device=dev))
        copt = torch.optim.Adam(critic.parameters(), lr=a.lr, eps=1e-5)
    pos_head, seen = None, {}
    if a.pos:
        pos_head = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 512)).to(dev)
        pos_head.load_state_dict(torch.load(a.pos_head, map_location=dev, weights_only=False)["head"])
        opt.add_param_group({"params": list(pos_head.parameters())})
        actor.encoder.register_forward_hook(lambda m, i, o: seen.update(x=o))
    start, spent, ck = 0, 0.0, out / "last.pt"
    if a.init:
        actor.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True)["actor"])
    if a.best_of:
        first = lambda x: x[: a.plan_watch]  # noqa: E731
        plan_watch = (pw.BoardState(**{f.name: first(getattr(watch[0], f.name)) for f in dataclasses.fields(watch[0])}), first(watch[1]))
    if ck.exists():
        d = torch.load(ck, map_location=dev, weights_only=True)
        actor.load_state_dict(d["actor"])
        opt.load_state_dict(d["opt"])
        if pos_head:
            pos_head.load_state_dict(d["pos_head"])
        if critic:
            critic.load_state_dict(d["critic"])
            copt.load_state_dict(d["copt"])
        start, spent = d["iter"], d["spent"]
        train_env = VecHideAndSeek(cfg, a.maps, map_pool=train_env.map_pool, seed=a.seed + 77 + start)
    torch.manual_seed(a.seed + start)
    log, t0 = (out / "log.jsonl").open("a"), time.time() - spent

    def monitor(it):
        torch_state = torch.get_rng_state(), torch.cuda.get_rng_state() if dev == "cuda" else None
        torch.manual_seed(99)
        s, more = play(*watch, 8, actor)[0], {}
        if a.best_of:
            _, _, best, _, _, snap = tournament(*plan_watch, a.k, actor)
            i = torch.arange(len(best), device=dev) * a.k + best
            more["plan"] = chase(snap, i.repeat_interleave(21)).mean().item()
        # 同じ地図の8本のうち、良かった半分の対戦で選べないので、散らばりだけを見る
        torch.set_rng_state(torch_state[0])
        if dev == "cuda":
            torch.cuda.set_rng_state(torch_state[1])
        print(f"[{it}] 見張り用{a.watch}地図 1本だけの得点 {s.mean():+.2f} " + "".join(f"{a.k}本から選んだ得点 {x:+.2f} " for x in more.values()) + f"（地図の間の誤差 {s.mean(1).std() / a.watch**.5:.2f}） "
              f"同じ地図の8本の散らばり {s.std(1).mean():.1f} {time.time() - t0:.0f}秒"
              + (f" 残り約{(a.iters - it) * (time.time() - t0) / it / 3600:.1f}時間" if 0 < it and a.iters < 100000 else ""), flush=True)
        log.write(json.dumps({"iter": it, "watch": s.mean().item(), "watch_std": s.std(1).mean().item()} | more) + "\n")
        log.flush()

    if start == 0:
        monitor(0)
    for it in range(start + 1, a.iters + 1):
        extra = {}
        if a.best_of:
            score, q, best, (g, v, c, old), end, _ = tournament(*boards(train_env), a.k, actor)
            r, t1 = score / SCALE, time.time()
            adv = best_of_adv(q / SCALE, a.best_of)
            adv = adv - adv.mean(1, keepdim=True)
            extra = {"best": q.gather(1, best[:, None]).mean().item(), "adv_std": adv.std().item()}
        else:
            score, (g, v, c, old), end = play(*boards(train_env), a.k, actor)
            t1 = time.time()
            r = score / SCALE
            adv = (r - r.mean(1, keepdim=True)) * a.k / (a.k - 1)  # 自分を除いた平均との差と同じ
        adv = adv.expand(4, *adv.shape)
        if critic:
            gs, vs = (torch.cat([x, y[None]]).view(5, -1, nh, *x.shape[2:]) for x, y in ((g, end[0]), (v, end[1])))
            with torch.no_grad(), amp:
                value = torch.stack([torch.cat([critic(x, y) for x, y in zip(p.split(4096), q.split(4096))]) for p, q in zip(gs, vs)])
            value = value.view(5, *r.shape)
            adv = lam_adv(r, value, a.lam)
            # 学ぶ前の予測で測る: 地図の中での得点との相関（0歩目は同じ盤面なので、地図の間の相関）
            z = lambda x: x - x.mean(1, keepdim=True)  # noqa: E731
            cor = lambda x, y: ((x * y).mean() / (x.square().mean() * y.square().mean()).sqrt().clamp(min=1e-9)).item()  # noqa: E731
            m0 = r.mean(1), value[0].mean(1)
            extra = {"v0": cor(m0[0] - m0[0].mean(), m0[1] - m0[1].mean())} | {f"v{8 * t}": cor(z(r), z(value[t])) for t in range(1, 5)}
            extra["v_mse"] = (value - r).square().mean().item()
            gs, vs, target = gs.flatten(0, 1), vs.flatten(0, 1), r.flatten().repeat(5)
            for _ in range(2):
                for i in torch.randperm(len(gs), device=dev).split(1024):
                    with amp:
                        pred = critic(gs[i], vs[i])
                    copt.zero_grad()
                    scaler.scale((pred - target[i]).square().mean()).backward()
                    scaler.unscale_(copt)
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    scaler.step(copt)
                    scaler.update()
        adv = adv.reshape(4, -1).repeat_interleave(nh, 1).flatten()
        g, v, c, old = (x.flatten(0, 1) for x in (g, v, c, old))
        with torch.no_grad():
            lp0 = torch.cat([prior(x, y).log_softmax(-1) for x, y in zip(g.split(8192), v.split(8192))])
        stat, pos_stat = [], []
        for _ in range(a.epochs if not critic or it > a.warmup else 1):
            for i in torch.randperm(len(g), device=dev).split(a.minibatch):
                lp = actor(g[i], v[i]).log_softmax(-1)
                new = lp.gather(1, c[i, None])[:, 0]
                ratio = (new - old[i]).exp()
                kl = (lp.exp() * (lp - lp0[i])).sum(-1).mean()
                pg = -torch.minimum(ratio * adv[i], ratio.clamp(1 - a.clip, 1 + a.clip) * adv[i]).mean()
                if critic and it <= a.warmup:  # 価値が育つまで、方策は動かさない
                    pg, kl = pg * 0, kl * 0
                opt.zero_grad()
                loss = pg + a.alpha * kl
                if pos_head:
                    pos, mate, box = position_loss(pos_head, seen["x"], g[i])
                    loss = loss + a.pos * pos
                    pos_stat.append(torch.stack([pos, mate, box]).detach())
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                opt.step()
                stat.append(torch.stack([kl, -(lp.exp() * lp).sum(-1).mean(), (old[i] - new).mean()]).detach())
        if pos_stat:
            extra |= dict(zip(("pos_loss", "mate", "box"), torch.stack(pos_stat[-len(pos_stat) // a.epochs :]).mean(0).tolist(), strict=True))
        kl, ent, step_kl = torch.stack(stat[-len(stat) // a.epochs :]).mean(0).tolist()
        rec = {"iter": it, "score": score.mean().item(), "spread": score.std(1).mean().item(), "kl": kl, "entropy": ent,
               "step_kl": step_kl, "sec": round(time.time() - t0, 1), "update_sec": round(time.time() - t1, 1)} | extra
        log.write(json.dumps(rec) + "\n")
        done = time.time() - t0 > a.hours * 3600 or it == a.iters
        if it % 5 == 0 or it < 4:
            print(" ".join(f"{k} {x:.3g}" if isinstance(x, float) else f"{k} {x}" for k, x in rec.items()), flush=True)
        if it % a.eval_every == 0 or done:
            monitor(it)
            torch.save({"actor": actor.state_dict(), "opt": opt.state_dict(), "iter": it, "spent": time.time() - t0}
                       | ({"pos_head": pos_head.state_dict()} if pos_head else {})
                       | ({"critic": critic.state_dict(), "copt": copt.state_dict()} if critic else {}), out / "tmp.pt")
            (out / "tmp.pt").replace(ck)
            if it % (a.eval_every * 10) == 0:
                torch.save({"actor": actor.state_dict(), "iter": it}, out / f"actor_{it}.pt")
        if done:
            break
    (out / "done").touch()


if __name__ == "__main__":
    main()
