#!/bin/bash
# 得点で選ぶ方法だけで N 周目を回す（Git Bash で実行）。run_iter_cmp.sh の得点の側と同じ。
# 過去の周のアーカイブは it0 … it4（4周目までは珍しさで選んだもの）と it5s … it$((N-1))s。
# 最後に、評価用の256地図で鬼と遊ばせて評価する（aiexp）。
# 使い方: bash experiments/skills/loop/run_iter_s.sh N PREV_VAE（例: 6 output/skills/runs/loop5s.pt）
# 環境変数 SEEKER に aiexp の ~/wam_peval からの鬼の方策のパス（seeker_ppo.py の seeker_*.pt）を渡すと、
# 得点で選ぶ処理と鬼との評価にその鬼を使う（案C）。ファイルができるまで待ってから始める。
# 環境変数 PER_MAP で、得点で選ぶときに地図ごとに残す本数を変えられる（既定は 16）。
# 途中で止めても、同じコマンドでもう一度実行すれば、終わった段階を飛ばして続きから進む。
set -e
N=$1; PREV_VAE=$2; P=$((N - 1))
cd "$(dirname "$0")/../../.."
export PYTHONIOENCODING=utf-8 SSH_AUTH_SOCK=~/.ssh/agent-aiexp.sock
PY=.venv/Scripts/python.exe
R=output/aiexp_team/rooms14_box6_prep32_big_g998_view10c135_2v2_seed0_250M
B=experiments/search_check/branch_check.py
L=output/skills/loop; M=output/skills/runs; O=output/search_check/branch
AIPY='$HOME/wam_hide_and_seek/.venv/bin/python'
log() { echo "[$(date +%H:%M:%S)] $*"; }

# ① 学習用の地図で探索（共通）
if [ ! -f $L/search$N/chunk255.npz ]; then
  $PY $B --run $R --method box_tt --maps 1024 --chunk-maps 4 --cands 512 --threads 12 \
    --skill $PREV_VAE --p-primitive 0.2 --train-maps --seed-offset $((10000 * N)) \
    --out $L/search$N > $L/search$N.log 2>&1
fi
log "探索 完了"

# 得点で選ぶ処理を aiexp で始めておく（その間に、こちらで珍しさの側を進める）
if [ -f $L/picks$N.npz ] || ssh -o BatchMode=yes aiexp "test -f ~/wam_peval/picks$N.log"; then
  log "得点で選ぶ処理は開始済み"
else
if [ -n "$SEEKER" ]; then
  until ssh -o BatchMode=yes aiexp "test -f ~/wam_peval/$SEEKER"; do sleep 60; done
  log "鬼 $SEEKER ができた"
fi
ssh -o BatchMode=yes aiexp "mkdir -p ~/wam_peval/search$N"
scp -q $L/search$N/*.npz aiexp:wam_peval/search$N/
scp -q experiments/search_check/score_select.py experiments/search_check/pipeline.py aiexp:wam_peval/
ssh -o BatchMode=yes aiexp "cd ~/wam_peval && rm -f picks$N.done && tmux new-session -d -s ss$N \
  'PYTHONPATH=\$HOME/wam_skills/src:\$HOME/wam_peval $AIPY score_select.py search$N picks$N.npz ${SEEKER:+--seeker $SEEKER} --per-map ${PER_MAP:-16} \
   --device cuda --threads 4 --run \$HOME/wam_search/run250M > picks$N.log 2>&1; touch picks$N.done'"
log "得点で選ぶ処理を aiexp で開始"
fi

train() {  # train NAME NEW_ARCHIVE
  local NAME=$1 NEW=$2 OLD DEMOS="" WEIGHTS="policy=0.25 random=0.25 new=0.25"
  [ -f $M/$NAME.pt ] && { log "$NAME 学習は済み"; return; }
  OLD=$($PY -c "print(round(0.25 / $N, 5))")
  for i in $(seq 0 $P); do
    F=it$i.npz; [ $i -ge 5 ] && F=it${i}s.npz
    DEMOS="$DEMOS it$i=$F"; WEIGHTS="$WEIGHTS it$i=$OLD"
  done
  scp -q $L/$NEW aiexp:wam_skills/
  scp -q $PREV_VAE aiexp:wam_skills/prev_$NAME.pt
  ssh -o BatchMode=yes aiexp "cd ~/wam_skills && export PYTHONPATH=\$HOME/wam_skills/src && \
    mkdir -p out/$NAME && cp out/fsq_all/*_train.npz out/fsq_all/*_val.npz out/$NAME/ && \
    $AIPY scripts/train_skill_vae.py --run \$HOME/wam_search/run250M --device cuda --reuse-data \
    --dedupe-idle --init prev_$NAME.pt --demos $DEMOS new=$NEW --weights $WEIGHTS \
    --steps 5000 --eval-every 1000 --out out/$NAME > out/$NAME.log 2>&1"
  scp -q aiexp:wam_skills/out/$NAME/skill_vae.pt $M/$NAME.pt
  scp -q aiexp:wam_skills/out/$NAME.log $M/
  log "$NAME 学習 完了"
}

evaluate() {  # evaluate NAME（32 個の chunk がそろっていれば飛ばす）
  [ -f $O/${1}_p02_box_tt/chunk031.npz ] && { log "$1 評価は済み"; return; }
  [ -f $O/$1/chunk031.npz ] || $PY $B --run $R --maps 1024 --threads 12 --skill $M/$1.pt --method random \
    --p-primitive 0 --out $O/$1 > /dev/null 2>&1
  $PY $B --run $R --maps 1024 --threads 12 --skill $M/$1.pt --method box_tt \
    --p-primitive 0.2 --out $O/${1}_p02_box_tt > /dev/null 2>&1
  log "$1 評価 完了"
}

new_part() {  # new_part OUT.npz [--picks PICKS]: アーカイブの新しい分だけを保存する
  local OUT=$1; shift
  [ -f $L/$OUT ] && return
  $PY experiments/search_check/loop_archive.py $L/search$N $L/it0.npz $L/tmp_$OUT --workers 12 "$@" \
    > $L/${OUT%.npz}.log 2>&1
  $PY -c "
import numpy as np
from wam_hide_and_seek.skills import PrepEpisodes
e = PrepEpisodes.load('$L/tmp_$OUT'); n0 = len(PrepEpisodes.load('$L/it0.npz').source)
e.select(np.arange(n0, len(e.source))).save('$L/$OUT')
"
  rm -f $L/tmp_$OUT
}

# 得点で選ぶ側
if [ ! -f $L/picks$N.npz ]; then
  until ssh -o BatchMode=yes aiexp "test -f ~/wam_peval/picks$N.done"; do sleep 30; done
  scp -q aiexp:wam_peval/picks$N.npz aiexp:wam_peval/picks$N.txt aiexp:wam_peval/picks$N.log $L/
fi
cat $L/picks$N.txt
new_part it${N}s.npz --picks $L/picks$N.npz
log "得点のアーカイブ 完了"
train loop${N}s it${N}s.npz
evaluate loop${N}s

(cd output/search_check && ../../$PY ../../experiments/search_check/analyze_branch.py branch/loop$((N - 1))s branch/loop${N}s \
  branch/loop$((N - 1))s_p02_box_tt branch/loop${N}s_p02_box_tt | tee summary_loop${N}s.txt)

# 鬼と遊ばせて評価する（評価用の256地図 = 最初の8 chunk）
if [ ! -f output/search_check/peval/loop${N}s.npz ]; then
  ssh -o BatchMode=yes aiexp "mkdir -p ~/wam_peval/branch/loop${N}s"
  scp -q $O/loop${N}s/chunk00[0-7].npz aiexp:wam_peval/branch/loop${N}s/
  scp -q experiments/search_check/planner_eval.py aiexp:wam_peval/
  ssh -o BatchMode=yes aiexp "cd ~/wam_peval && PYTHONPATH=\$HOME/wam_skills/src:\$HOME/wam_peval $AIPY planner_eval.py \
    out$N loop${N}s=branch/loop${N}s ${SEEKER:+loop$((N - 1))s=branch/loop$((N - 1))s random=branch/eval_random --seeker $SEEKER} --maps 256 --device cuda --batch 4096 --threads 4 \
    --run \$HOME/wam_search/run250M > peval$N.log 2>&1"
  mkdir -p output/search_check/peval/out$N
  scp -q "aiexp:wam_peval/out$N/*.npz" output/search_check/peval/out$N/
  cp output/search_check/peval/out$N/loop${N}s.npz output/search_check/peval/
  ssh -o BatchMode=yes aiexp "cat ~/wam_peval/peval$N.log" | tee output/search_check/peval/summary_loop${N}s.txt
fi
log "鬼との評価 完了"
