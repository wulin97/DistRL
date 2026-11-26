#!/bin/bash
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${H1_PYTHON:-python}
RUN="PYTHONPATH=src OMP_NUM_THREADS=1 MUJOCO_GL=egl $PY scripts/action_ranking_probe.py"
echo "[$(date)] B: 500k Brier / CE-Trunk"
for env in h1hand-slide-v0 dm_control/humanoid-run-v0; do tag=$(echo $env | sed 's/dm_control\///; s/-v0//')
  for m in huber mean_ce cat_huber cat_brier p1_ce_aux; do for s in 0 1 2 3 4; do
    f=outputs/action_ranking/brier_500k/${tag}_${m}_seed${s}_500000.json; [ -f $f ] || echo "$env $m $s $f"
  done; done; done | xargs -P 20 -L 1 bash -c "$RUN"' --env-id $0 --method $1 --seed $2 --step 500000 --output $3 > ${3%.json}.log 2>&1; echo "B $0 $1 s$2 rc=$?"'
echo "[$(date)] A: build shared pools"
for spec in "h1hand-walk-v0 huber,mean_ce,c51" "h1hand-run-v0 huber,cat_huber,mean_ce,c51" "h1hand-slide-v0 huber,cat_huber,mean_ce,c51"; do
  set -- $spec; for s in 0 1 2; do p=outputs/action_ranking/shared/${1%-v0}_seed${s}_1000000.pkl; [ -f $p ] || echo "$1 $2 $s $p"; done
done | xargs -P 9 -L 1 bash -c "$RUN"' --env-id $0 --build-pool $1 --seed $2 --step 1000000 --pool $3 > ${3%.pkl}.pool.log 2>&1; echo "pool $0 s$2 rc=$?"'
echo "[$(date)] A: evaluate on shared pools"
for spec in "h1hand-walk-v0 huber mean_ce c51" "h1hand-run-v0 huber cat_huber mean_ce c51" "h1hand-slide-v0 huber cat_huber mean_ce c51"; do
  set -- $spec; env=$1; shift; for m in "$@"; do for s in 0 1 2; do
    p=outputs/action_ranking/shared/${env%-v0}_seed${s}_1000000.pkl; f=outputs/action_ranking/shared/${env%-v0}_${m}_seed${s}_1000000.json
    [ -f $f ] || echo "$env $m $s $p $f"; done; done
done | xargs -P 20 -L 1 bash -c "$RUN"' --env-id $0 --method $1 --seed $2 --step 1000000 --pool $3 --output $4 > ${4%.json}.log 2>&1; echo "A $0 $1 s$2 rc=$?"'
echo "[$(date)] DONE"
