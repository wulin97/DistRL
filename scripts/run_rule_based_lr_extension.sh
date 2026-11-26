#!/bin/bash
# 学习率网格扩展：在规则化探针选定的窗口上补跑 SGD {10,30} 与 Adam {3e-3,1e-2}。
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT=outputs/fixed_data_probe/rule_based; mkdir -p $OUT/lr_extension
DATA="--min-train-transitions 4000 --min-valid-transitions 2000"
pyfor() { if [[ $1 == h1* ]]; then echo ${H1_PYTHON:-python}; else echo ${PYTHON:-python}; fi; }
tagof() { echo $1 | sed 's/dm_control\///; s/-v0//'; }
echo "[$(date)] start"
while read env seed old new q; do PY=$(pyfor $env); tag=$(tagof $env)
  for init in cat_huber mean_ce; do f=$OUT/lr_extension/${tag}_seed${seed}_${init}_init.json
    [ -f $f ] || PROBE_ENV_ID=$env PYTHONPATH=src:scripts PROBE_SEED=$seed $PY scripts/run_probe_ablations.py --device cuda:1 \
      --initial-method $init --old-step $old --new-step $new $DATA --orders 2 --no-conflict-only --lr-only \
      --adam-lrs 3e-3 1e-2 --sgd-lrs 10 30 --output $f > ${f%.json}.log 2>&1
    echo "  $tag s$seed $init rc=$?"
  done
done < $OUT/selected.txt
echo "[$(date)] DONE"
