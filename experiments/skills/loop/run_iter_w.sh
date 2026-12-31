#!/bin/bash
# 周ごとの重みでループを1周回す（Git Bash で実行）。run_iter.sh との違いは学習の重みだけ。
# 使い方: bash experiments/skills/loop/run_iter_w.sh N PREV_VAE
#   N 周目（4 以上）。PREV_VAE は前の周の VAE（例: output/skills/runs/loop3w.pt）。
#   アーカイブは周ごとのファイル output/skills/loop/it0.npz … it$((N-1)).npz（aiexp にも置いてある）。
#   学習の重み: 方策 25%、ランダム 25%、アーカイブ 50%（最新の周に半分、残りを過去の周で等分）。
# aiexp の鍵（SSH_AUTH_SOCK=~/.ssh/agent-aiexp.sock）が要る。
set -e
N=$1; PREV_VAE=$2; P=$((N - 1))
cd "$(dirname "$0")/../../.."
export PYTHONIOENCODING=utf-8 SSH_AUTH_SOCK=~/.ssh/agent-aiexp.sock
PY=.venv/Scripts/python.exe
R=output/aiexp_team/rooms14_box6_prep32_big_g998_view10c135_2v2_seed0_250M
B=experiments/search_check/branch_check.py
L=output/skills/loop; M=output/skills/runs; O=output/search_check/branch
NAME=loop${N}w

# ① 学習用の地図で探索
$PY $B --run $R --method box_tt --maps 1024 --chunk-maps 4 --cands 512 --threads 12 \
  --skill $PREV_VAE --p-primitive 0.2 --train-maps --seed-offset $((10000 * N)) \
  --out $L/search${N}w > $L/search${N}w.log 2>&1
# ②〜④ 選んで、消して、詰める（前のアーカイブとしては空でない最小のもの it0 を渡し、新しい分だけ取り出す）
$PY experiments/search_check/loop_archive.py $L/search${N}w $L/it0.npz $L/tmp_archive.npz \
  --workers 12 > $L/archive${N}w.log 2>&1
$PY -c "
import numpy as np
from wam_hide_and_seek.skills import PrepEpisodes
e = PrepEpisodes.load('$L/tmp_archive.npz'); n0 = len(PrepEpisodes.load('$L/it0.npz').source)
e.select(np.arange(n0, len(e.source))).save('$L/it$N.npz')
"
rm -f $L/tmp_archive.npz
# ⑤ aiexp で前の VAE から 5000 歩続けて学習（周ごとの重み）
DEMOS=""; WEIGHTS="policy=0.25 random=0.25 it$N=0.25"
OLD=$($PY -c "print(round(0.25 / $N, 5))")
for i in $(seq 0 $P); do DEMOS="$DEMOS it$i=it$i.npz"; WEIGHTS="$WEIGHTS it$i=$OLD"; done
DEMOS="$DEMOS it$N=it$N.npz"
scp -q $L/it$N.npz aiexp:wam_skills/
scp -q $PREV_VAE aiexp:wam_skills/prev_vae.pt
ssh -o BatchMode=yes aiexp "cd ~/wam_skills && export PYTHONPATH=\$HOME/wam_skills/src && \
  mkdir -p out/$NAME && cp out/fsq_all/*_train.npz out/fsq_all/*_val.npz out/$NAME/ && \
  \$HOME/wam_hide_and_seek/.venv/bin/python scripts/train_skill_vae.py \
  --run \$HOME/wam_search/run250M --device cuda --reuse-data --dedupe-idle --init prev_vae.pt \
  --demos $DEMOS --weights $WEIGHTS --steps 5000 --eval-every 1000 --out out/$NAME > out/$NAME.log 2>&1"
scp -q aiexp:wam_skills/out/$NAME/skill_vae.pt $M/$NAME.pt
scp -q aiexp:wam_skills/out/$NAME.log $M/
# ⑥ 評価用の地図で評価
$PY $B --run $R --maps 1024 --threads 12 --skill $M/$NAME.pt --method random \
  --p-primitive 0 --out $O/$NAME > /dev/null 2>&1
$PY $B --run $R --maps 1024 --threads 12 --skill $M/$NAME.pt --method box_tt \
  --p-primitive 0.2 --out $O/${NAME}_p02_box_tt > /dev/null 2>&1
(cd output/search_check && ../../$PY ../../experiments/search_check/analyze_branch.py branch/$NAME branch/${NAME}_p02_box_tt)
