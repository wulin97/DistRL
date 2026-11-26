#!/bin/bash
# 时间窗口检验：H1-Slide / H1-Run seeds 0–2，固定窗口 500k→1M（规则见 docs/PROBE_RULE_BASED_2026-11-13.md）
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT=outputs/fixed_data_probe/window_500k_1m
PY=${H1_PYTHON:-python}
echo "[$(date)] start"
for env in h1hand-slide-v0 h1hand-run-v0; do tag=${env%-v0}
  for seed in 0 1 2; do for init in cat_huber mean_ce; do
    f=$OUT/${tag}_seed${seed}_${init}_init.json
    [ -f $f ] && continue
    for part in main ext; do
      if [ $part = main ]; then extra="--adam-lrs 1e-4 3e-4 1e-3 --sgd-lrs 0.01 0.03 0.1 0.3 1 3"; o=$f
      else extra="--lr-only --adam-lrs 3e-3 1e-2 --sgd-lrs 10 30"; o=${f%.json}.ext.json; fi
      PROBE_ONLINE_TARGET_FALLBACK=1 PROBE_ENV_ID=$env PYTHONPATH=src:scripts PROBE_SEED=$seed MUJOCO_GL=egl $PY scripts/run_probe_ablations.py --device cuda:1 \
        --initial-method $init --old-step 500000 --new-step 1000000 --min-train-transitions 4000 --min-valid-transitions 2000 \
        --orders 2 --no-conflict-only $extra --output $o > ${o%.json}.log 2>&1
      echo "  $tag s$seed $init $part rc=$?"
    done
  done; done
done
echo "[$(date)] DONE"
