#!/bin/bash
# N 周目を、アーカイブの選び方だけを変えて2通り回す（Git Bash で実行）。探索（①）は共通。
#   loop${N}w: 今の選び方（箱の配置の珍しさ、loop_archive.py）
#   loop${N}s: 鬼と遊ばせた得点で選ぶ（score_select.py を aiexp の GPU で実行）
# どちらも学習の重みは run_iter_w.sh と同じ（方策 25%、ランダム 25%、アーカイブ 50%、うち最新の周に半分）。
# 過去の周のアーカイブは it0.npz … it$((N-1)).npz。
# 使い方: bash experiments/skills/loop/run_iter_cmp.sh N PREV_VAE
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
ssh -o BatchMode=yes aiexp "mkdir -p ~/wam_peval/search$N"
scp -q $L/search$N/*.npz aiexp:wam_peval/search$N/
scp -q experiments/search_check/score_select.py experiments/search_check/pipeline.py aiexp:wam_peval/
ssh -o BatchMode=yes aiexp "cd ~/wam_peval && rm -f picks$N.done && tmux new-session -d -s ss$N \
  'PYTHONPATH=\$HOME/wam_skills/src:\$HOME/wam_peval $AIPY score_select.py search$N picks$N.npz \
   --device cuda --threads 4 --run \$HOME/wam_search/run250M > picks$N.log 2>&1; touch picks$N.done'"
log "得点で選ぶ処理を aiexp で開始"
fi

train() {  # train NAME NEW_ARCHIVE
  local NAME=$1 NEW=$2 OLD DEMOS="" WEIGHTS="policy=0.25 random=0.25 new=0.25"
  [ -f $M/$NAME.pt ] && { log "$NAME 学習は済み"; return; }
  OLD=$($PY -c "print(round(0.25 / $N, 5))")
  for i in $(seq 0 $P); do DEMOS="$DEMOS it$i=it$i.npz"; WEIGHTS="$WEIGHTS it$i=$OLD"; done
  scp -q $L/$NEW aiexp:wam_skills/
  scp -q $PREV_VAE aiexp:wam_skills/prev_$NAME.pt
  ssh -o BatchMode=yes aiexp "cd ~/wam_skills && export PYTHONPATH=\$HOME/wam_skills/src && \
    for i in \$(seq 0 $P); do [ -f it\$i.npz ] || exit 3; done && \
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

# 珍しさで選ぶ側
new_part it${N}w.npz
log "珍しさのアーカイブ 完了"
train loop${N}w it${N}w.npz
evaluate loop${N}w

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

(cd output/search_check && ../../$PY ../../experiments/search_check/analyze_branch.py branch/loop$((N - 1))w branch/loop${N}w branch/loop${N}s \
  branch/loop$((N - 1))w_p02_box_tt branch/loop${N}w_p02_box_tt branch/loop${N}s_p02_box_tt \
  | tee summary_loop${N}_select.txt)
