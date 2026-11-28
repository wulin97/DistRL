#!/bin/bash
# 补充实验（g1b_x）开跑前检查：Humanoid-Run 用 DMC 环境，H1-Slide 用 H1 环境。
# 用法：PYTHON=<DMC 环境 python> H1_PYTHON=<H1 环境 python> bash experiments/online_tests/preflight_supplement.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
PY=${PYTHON:-python}; H1=${H1_PYTHON:?需要设置 H1_PYTHON}
export MUJOCO_GL=${MUJOCO_GL:-egl} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p appg_results/preflight_supplement
echo "== 1/4 环境快照（两个环境）"
PYTHON=$PY bash experiments/online_tests/env_snapshot.sh
PYTHON=$H1 bash experiments/online_tests/env_snapshot.sh
echo "== 2/4 H1 环境：torch / sm_120 / humanoid-bench commit"
$H1 - <<'PY'
import torch, os, subprocess, humanoid_bench
assert torch.cuda.is_available() and "sm_120" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
d = os.path.dirname(os.path.dirname(humanoid_bench.__file__))
c = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("torch", torch.__version__, "humanoid-bench", c)
assert c.startswith("cb1189039151"), f"humanoid-bench commit 不一致: {c}"
PY
echo "== 3/4 环境创建"
$PY -c "import sys; sys.path.insert(0,'src'); from return_decomp.envs import make_env; e=make_env('dm_control/humanoid-run-v0',0,0,False,'')(); o,_=e.reset(seed=0); print('humanoid-run ok', o.shape)"
for env in h1hand-slide-v0 h1hand-run-v0 h1hand-walk-v0; do
  $H1 -c "import sys; sys.path.insert(0,'src'); from return_decomp.envs import make_env; e=make_env('$env',0,0,False,'')(); o,_=e.reset(seed=0); print('$env ok', o.shape)"
done
echo "== 4/4 短训练（3000 步）：两个拆分变体 + CE-Trunk / CE-Trunk-Ctrl / 辅助 Brier"
for spec in "$PY dm_control/humanoid-run-v0 split_brier_head_ce_trunk" "$H1 h1hand-slide-v0 split_ce_head_brier_trunk" "$H1 h1hand-run-v0 p1_ce_aux" "$H1 h1hand-walk-v0 p1_huber_aux" "$PY dm_control/humanoid-walk-v0 p1_brier_aux"; do
  set -- $spec; start=$(date +%s)
  $1 train.py --critic-variant $3 --env-id $2 --total-timesteps 3000 --learning-starts 1000 --eval-frequency 3000 \
     --eval-episodes 1 --v-min -10 --v-max 40 --no-track --experiment-stage preflight-x \
     --output-dir appg_results/preflight_supplement/outputs | tail -1
  echo "   用时 $(( $(date +%s) - start )) s : $2 $3"
done
echo "补充 preflight 全部通过。"
