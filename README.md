# wam_hide_and_seek

2D格子かくれんぼで、WAM（World Action Model）エージェントを自己対戦させる実験。

## セットアップ

[uv](https://docs.astral.sh/uv/) が必要（Python 3.14 は uv が自動で用意する）。

```sh
uv sync
uv run pytest
```

- Linux（Azure の GPU VM など）では、PyPI 版の torch が CUDA 対応版として入る。Windows では CPU 版になる。
- Lint とフォーマット：`uv run ruff check .`、`uv run ruff format .`
- 環境の速度計測：`uv run python scripts/bench_env.py`（`--help` でオプション一覧）
- ランダムエージェントの動画：`uv run python scripts/random_rollout.py`（`output/random_rollout.mp4` に保存。`--n-boxes 2` で箱を置く）
- PPO の学習：`uv run python scripts/train_ppo.py --run-name <名前>`（ログとチェックポイントは `output/<名前>/` に保存。`--resume` で再開。`--n-boxes 2` で箱を置き、箱の使い方も記録する。`--n-rooms 1 4` でマップを出入口のある1〜4部屋に分け、`--prep-steps` で準備の長さを変える。`--central-critic` で、盤面全体を見る価値ネットワークを学習中の採点に使う。方策が見るものは変わらない）
- PPO の学習速度の計測：`uv run python scripts/bench_ppo.py`（GPU があれば GPU で測る）
- Colab での学習：[notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) を Colab で開き、上から順に実行する（結果は Google ドライブに保存され、接続が切れても続きから再開できる）
- 細長い箱ありの2対2の Colab での学習：[notebooks/train_long_boxes_colab.ipynb](notebooks/train_long_boxes_colab.ipynb)（設定済み。すべてのセルを実行すると、評価と動画の作成まで進む）
- 世界モデルを使った学習（Dyna-PSRO の応答計算）：[notebooks/train_dyna_colab.ipynb](notebooks/train_dyna_colab.ipynb)。`scripts/train_world_model.py` で世界モデルを、`scripts/train_dyna.py` で固定した相手に勝つ方策を学習し、`scripts/compare_dyna.py` で条件を比べる（使い方は各スクリプトの冒頭）
- 学習ログの表示：`uv run tensorboard --logdir output`
- 学習した方策の評価：`uv run python scripts/evaluate.py output/<名前>`（ランダムな相手などと総当たりで対戦し、勝率を表示。複数の学習結果も比べられる）
- 学習の段階ごとの動画：`uv run python scripts/record_policies.py output/<名前>`（過去から最新までの方策の試合を、同じマップで横に並べて `output/<名前>/stages.mp4` に保存）

## 構成

- `src/wam_hide_and_seek/`：パッケージ本体（環境・エージェント・学習）
- `src/wam_hide_and_seek/envs/`：かくれんぼ環境（学習用のバッチ環境 `VecHideAndSeek` と、PettingZoo 形式の `HideAndSeekParallelEnv`）。`EnvConfig(n_boxes=2)` で、つかんで運べる箱と、隠れる側だけが使える固定が加わる（既定は箱なし）。`n_long_boxes=3` を足すと、そのうち3個が1×3マスの細長い箱になる（長さは `long_box_length`。向きは試合ごとにランダムで、運んでも変わらない）。`EnvConfig(n_rooms=(1, 4))` で、ランダムな壁の代わりに、出入口が1マスの部屋に分かれたマップになる。`EnvConfig(team_start_distance=2)` で、味方どうしが2歩以内の近さから始まる（既定は全員ばらばら）
- `src/wam_hide_and_seek/ppo/`：PPO の自己対戦（方策ネットワーク、盤面全体を見る価値ネットワーク、データ収集、更新、過去の相手のプール）
- `src/wam_hide_and_seek/world_model/`：世界モデル（盤面の変化と、見える範囲を予測するネットワーク）と、その中で行う想像の試合。細長い箱には未対応
- `src/wam_hide_and_seek/skills/`：準備中の行動のかたまりを符号にまとめる VAE（計画の候補を作る。学習は `scripts/train_skill_vae.py`）
- `src/wam_hide_and_seek/evaluation.py`：学習した方策の読み込み、対戦、勝率などの集計、録画
- `scripts/`：PPO の学習、評価、速度計測、動画作成のスクリプト
- `notebooks/`：Colab で学習するためのノートブック
- `experiments/`：探索・世界モデルの中での計画・候補作りの強化学習の実験に使ったスクリプト（下の「実験のスクリプト」）
- `tests/`：テスト

## 実験のスクリプト

`experiments/` は、実験に使ったスクリプトを、ほぼそのまま残したもの。書き方をそろえていないので ruff の対象から外してあり、テストもない。

- `experiments/search_check/`：探索、試合のたびの計画、候補を作る VAE の強化学習、それらの測定。使い方は各スクリプトの冒頭
- `experiments/skills/loop/`：「探索 → 手順を選ぶ → VAE を学習 → 評価」を1周回すシェルスクリプト（Git Bash 用。学習は SSH でつないだ GPU マシンで行う）

リポジトリの一番上で実行する。重みと結果は git に入れていないので、`output/search_check/` と `output/skills/` に別に用意する。たとえば、候補を増やした計画の結果を比べる：

```sh
uv run python experiments/search_check/rl_many_compare.py best16 x4 pre
```

例外は `code_rl.py`、`il_rank.py`、`il_demo_check.py`、`pos_head.py`、`rl_many_cands.py`、`rl_many_wmreplay.py`、`rl_spread.py`。GPU マシンの1つのフォルダーに、スクリプトと重みを並べて動かしたときのパスのまま（`loop8s.pt`、`branch/loop8s` など）になっている。
