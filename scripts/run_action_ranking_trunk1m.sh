#!/bin/bash
# 1M 补充实验 checkpoint 的动作排序探针（与 pilot 的 1M 设定相同）。
# 用法：bash run_action_ranking_trunk1m.sh <结果根目录> <env-id> <方法...>
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${H1_PYTHON:-python}
ROOT=$1; shift; ENV=$1; shift; tag=${ENV%-v0}
RUN="PYTHONPATH=src OMP_NUM_THREADS=1 MUJOCO_GL=egl $PY scripts/action_ranking_probe.py --extra-checkpoint-root $ROOT/outputs/checkpoints"
echo "[$(date)] 1M $ENV: $*"
for m in "$@"; do for s in 0 1 2 3 4; do
  f=outputs/action_ranking/trunk_1m/${tag}_${m}_seed${s}_1000000.json; [ -f $f ] || echo "$m $s $f"
done; done | xargs -P 12 -L 1 bash -c "$RUN"' --env-id '$ENV' --method $0 --seed $1 --step 1000000 --output $2 > ${2%.json}.log 2>&1; echo "$0 s$1 rc=$?"'
echo "[$(date)] DONE $ENV"
