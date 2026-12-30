#!/bin/bash
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT=outputs/action_ranking/pilot
PY=${H1_PYTHON:-python}
{ for env in h1hand-run-v0 h1hand-slide-v0; do for s in 0 1 2; do for st in 500000 1000000; do
  f=$OUT/${env%-v0}_cat_huber_seed${s}_${st}.json; [ -f $f ] || echo "$env cat_huber $s $st $f"
done; done; done
for s in 0 1 2; do   # H1-Walk, 1M steps
  f=$OUT/h1hand-walk_cat_huber_seed${s}_1000000.json; [ -f $f ] || echo "h1hand-walk-v0 cat_huber $s 1000000 $f"
done; } | xargs -P 12 -L 1 bash -c 'PYTHONPATH=src OMP_NUM_THREADS=1 MUJOCO_GL=egl '"$PY"' scripts/action_ranking_probe.py --env-id $0 --method $1 --seed $2 --step $3 --output $4 > ${4%.json}.log 2>&1; echo "$0 $1 s$2 $3 rc=$?"'
echo DONE
