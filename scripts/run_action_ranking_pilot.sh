#!/bin/bash
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT=outputs/action_ranking/pilot
PY=${H1_PYTHON:-python}
for env in h1hand-walk-v0 h1hand-run-v0 h1hand-slide-v0; do for m in huber mean_ce c51; do for s in 0 1 2; do for st in 500000 1000000; do
  f=$OUT/${env%-v0}_${m}_seed${s}_${st}.json; [ -f $f ] || echo "$env $m $s $st $f"
done; done; done; done | xargs -P 18 -L 1 bash -c 'PYTHONPATH=src OMP_NUM_THREADS=1 MUJOCO_GL=egl '"$PY"' scripts/action_ranking_probe.py --env-id $0 --method $1 --seed $2 --step $3 --output $4 > ${4%.json}.log 2>&1; echo "$0 $1 s$2 $3 rc=$?"'
echo DONE
