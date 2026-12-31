#!/bin/bash
# 8周目の学習だけを、it5s〜it7s を地図ごとに上位4本に絞ったもの（refilter.py 4）でやり直す（loop8f）。
# loop8s との違いは、この3つのアーカイブの本数だけ（初期値 loop7s、重み、it0〜4、it8s は同じ）。
# 途中で止めても、同じコマンドでもう一度実行すれば続きから進む。
set -e
cd "$(dirname "$0")/../../.."
export PYTHONIOENCODING=utf-8 SSH_AUTH_SOCK=~/.ssh/agent-aiexp.sock
PY=.venv/Scripts/python.exe; NAME=loop8f
R=output/aiexp_team/rooms14_box6_prep32_big_g998_view10c135_2v2_seed0_250M
B=experiments/search_check/branch_check.py; O=output/search_check/branch
L=output/skills/loop; M=output/skills/runs; V=output/search_check/peval
AIPY='$HOME/wam_hide_and_seek/.venv/bin/python'
log() { echo "[$(date +%H:%M:%S)] $*"; }
if [ ! -f $M/$NAME.pt ]; then
  scp -q $L/it[567]s_top4.npz aiexp:wam_skills/
  D=""; W="policy=0.25 random=0.25 new=0.25"
  for i in 0 1 2 3 4 5 6 7; do
    F=it$i.npz; [ $i -ge 5 ] && F=it${i}s_top4.npz
    D="$D it$i=$F"; W="$W it$i=0.03125"
  done
  ssh -o BatchMode=yes aiexp "cd ~/wam_skills && export PYTHONPATH=\$HOME/wam_skills/src && \
    mkdir -p out/$NAME && cp out/fsq_all/*_train.npz out/fsq_all/*_val.npz out/$NAME/ && \
    $AIPY scripts/train_skill_vae.py --run \$HOME/wam_search/run250M --device cuda --reuse-data \
    --dedupe-idle --init prev_loop8s.pt --demos $D new=it8s.npz --weights $W \
    --steps 5000 --eval-every 1000 --out out/$NAME > out/$NAME.log 2>&1"
  scp -q aiexp:wam_skills/out/$NAME.log $M/
  scp -q aiexp:wam_skills/out/$NAME/skill_vae.pt $M/$NAME.pt
fi
log "学習 完了"
[ -f $O/$NAME/chunk031.npz ] || $PY $B --run $R --maps 1024 --threads 12 --skill $M/$NAME.pt \
  --method random --p-primitive 0 --out $O/$NAME > /dev/null 2>&1
log "候補（VAE だけ） 完了"
# 鬼との評価（aiexp）と、box_tt の候補（このPC）は別の計算機なので並行で進める。
# loop7s・loop8s・ランダムの結果は out8 のものを使う（同じ鬼・同じ乱数で、値が完全に再現することを確認済み）
peval() {
  [ -f $V/out8/$NAME.npz ] && return
  ssh -o BatchMode=yes aiexp "mkdir -p ~/wam_peval/branch/$NAME"
  scp -q $O/$NAME/chunk00[0-7].npz aiexp:wam_peval/branch/$NAME/
  ssh -o BatchMode=yes aiexp "cd ~/wam_peval && PYTHONPATH=\$HOME/wam_skills/src:\$HOME/wam_peval $AIPY planner_eval.py \
    out8f $NAME=branch/$NAME --seeker seeker2/seeker_0244.pt --maps 256 --device cuda --batch 4096 --threads 4 \
    --run \$HOME/wam_search/run250M > peval8f.log 2>&1"
  scp -q aiexp:wam_peval/peval8f.log $V/summary_$NAME.txt
  scp -q aiexp:wam_peval/out8f/$NAME.npz $V/out8/
}
peval & PID=$!
[ -f $O/${NAME}_p02_box_tt/chunk031.npz ] || $PY $B --run $R --maps 1024 --threads 12 --skill $M/$NAME.pt \
  --method box_tt --p-primitive 0.2 --out $O/${NAME}_p02_box_tt > /dev/null 2>&1
(cd output/search_check && ../../$PY ../../experiments/search_check/analyze_branch.py branch/loop7s branch/loop8s branch/$NAME \
  branch/loop7s_p02_box_tt branch/loop8s_p02_box_tt branch/${NAME}_p02_box_tt | tee summary_$NAME.txt)
log "候補 完了"
wait $PID
cat $V/summary_$NAME.txt
log "鬼との評価 完了"
