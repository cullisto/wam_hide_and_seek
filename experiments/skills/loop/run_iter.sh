#!/bin/bash
# 探索 → アーカイブに追加 → VAE を続けて学習 → 評価 のループを1周回す（Git Bash で実行）。
# 使い方: bash experiments/skills/loop/run_iter.sh N
#   N 周目。前の周の VAE は output/skills/runs/loop$((N-1)).pt（1周目は compact_w50.pt）、
#   前のアーカイブは output/skills/loop/archive$((N-1)).npz（1周目は archive_compact.npz）。
# aiexp の鍵（SSH_AUTH_SOCK=~/.ssh/agent-aiexp.sock）が要る。
set -e
N=$1; P=$((N - 1))
cd "$(dirname "$0")/../../.."
export PYTHONIOENCODING=utf-8 SSH_AUTH_SOCK=~/.ssh/agent-aiexp.sock
PY=.venv/Scripts/python.exe
R=output/aiexp_team/rooms14_box6_prep32_big_g998_view10c135_2v2_seed0_250M
B=experiments/search_check/branch_check.py
L=output/skills/loop; M=output/skills/runs; O=output/search_check/branch
if [ "$N" = 1 ]; then PREV_VAE=$M/compact_w50.pt; PREV_ARC=output/skills/archive_compact.npz
else PREV_VAE=$M/loop$P.pt; PREV_ARC=$L/archive$P.npz; fi

# ① 学習用の地図で探索（地図1024枚 x 512本、VAE + 枝分かれ + 置換表 + 20% ランダム）
$PY $B --run $R --method box_tt --maps 1024 --chunk-maps 4 --cands 512 --threads 12 \
  --skill $PREV_VAE --p-primitive 0.2 --train-maps --seed-offset $((10000 * N)) \
  --out $L/search$N > $L/search$N.log 2>&1
# ②〜④ 候補を選び、意味のない行動を消し、STAY を詰めて、前のアーカイブにつなぐ
$PY experiments/search_check/loop_archive.py $L/search$N $PREV_ARC $L/archive$N.npz \
  --workers 12 > $L/archive$N.log 2>&1
# ⑤ aiexp で前の VAE から 5000 歩続けて学習
scp -q $L/archive$N.npz aiexp:wam_skills/
scp -q $PREV_VAE aiexp:wam_skills/prev_vae.pt
ssh -o BatchMode=yes aiexp "cd ~/wam_skills && bash loop_train.sh loop$N prev_vae.pt archive$N.npz"
scp -q aiexp:wam_skills/out/loop$N/skill_vae.pt $M/loop$N.pt
# ⑥ 評価用の地図で評価（VAE だけ / VAE + 枝分かれ + 置換表）
$PY $B --run $R --maps 1024 --threads 12 --skill $M/loop$N.pt --method random \
  --p-primitive 0 --out $O/loop$N > /dev/null 2>&1
$PY $B --run $R --maps 1024 --threads 12 --skill $M/loop$N.pt --method box_tt \
  --p-primitive 0.2 --out $O/loop${N}_p02_box_tt > /dev/null 2>&1
(cd output/search_check && ../../$PY ../../experiments/search_check/analyze_branch.py branch/loop$N branch/loop${N}_p02_box_tt)
