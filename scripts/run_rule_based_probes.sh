#!/bin/bash
# 规则化固定数据探针：筛选窗口 -> 每 seed 取最大漂移窗口 -> 两种初始化完整消融。规则见 docs/PROBE_RULE_BASED_2026-11-13.md
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT=outputs/fixed_data_probe/rule_based; mkdir -p $OUT/screen $OUT/ablation
DATA="--min-train-transitions 4000 --min-valid-transitions 2000"
pyfor() { if [[ $1 == h1* ]]; then echo ${H1_PYTHON:-python}; else echo ${PYTHON:-python}; fi; }
tagof() { echo $1 | sed 's/dm_control\///; s/-v0//'; }
INSTANCES="dm_control/humanoid-walk-v0:0 dm_control/humanoid-walk-v0:1 dm_control/humanoid-walk-v0:2 dm_control/humanoid-walk-v0:3 dm_control/humanoid-walk-v0:4 dm_control/humanoid-walk-v0:5 dm_control/humanoid-walk-v0:6 dm_control/humanoid-walk-v0:7 dm_control/humanoid-walk-v0:8 dm_control/humanoid-walk-v0:9 dm_control/humanoid-run-v0:3 dm_control/humanoid-run-v0:4 h1hand-slide-v0:3 h1hand-slide-v0:4"
echo "[$(date)] screening"
for inst in $INSTANCES; do env=${inst%:*}; seed=${inst#*:}; PY=$(pyfor $env); tag=$(tagof $env)
  for w in "100000 200000" "150000 250000" "200000 300000" "250000 350000" "300000 400000"; do set -- $w
    f=$OUT/screen/${tag}_seed${seed}_${1}_${2}.json
    [ -f $f ] || PROBE_ENV_ID=$env PYTHONPATH=src:scripts PROBE_SEED=$seed $PY scripts/run_probe_ablations.py --device cuda:1 \
      --initial-method mean_ce --old-step $1 --new-step $2 --screen $DATA --output $f > /dev/null 2>&1 || echo "screen FAIL $tag s$seed $1"
  done
done
echo "[$(date)] selecting windows"
${PYTHON:-python} - > $OUT/selected.txt <<'PY'
import json, glob, collections
best = {}
for f in glob.glob("outputs/fixed_data_probe/rule_based/screen/*.json"):
    d = json.load(open(f)); k = (d["env"], d["seed"])
    if k not in best or d["init_q_mae"] > best[k]["init_q_mae"]:
        best[k] = d
for (env, seed), d in sorted(best.items()):
    print(env, seed, d["old_step"], d["new_step"], f'{d["init_q_mae"]:.3f}')
PY
cat $OUT/selected.txt
echo "[$(date)] ablations"
while read env seed old new q; do PY=$(pyfor $env); tag=$(tagof $env)
  for init in cat_huber mean_ce; do f=$OUT/ablation/${tag}_seed${seed}_${init}_init.json
    [ -f $f ] || PROBE_ENV_ID=$env PYTHONPATH=src:scripts PROBE_SEED=$seed $PY scripts/run_probe_ablations.py --device cuda:1 \
      --initial-method $init --old-step $old --new-step $new $DATA --orders 2 --no-conflict-only \
      --adam-lrs 1e-4 3e-4 1e-3 --sgd-lrs 0.01 0.03 0.1 0.3 1 3 --output $f > ${f%.json}.log 2>&1
    echo "  $tag s$seed $init ${old}->${new} rc=$?"
  done
done < $OUT/selected.txt
echo "[$(date)] DONE"
