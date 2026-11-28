#!/bin/bash
# SAC 包开跑前检查（A4500 等非 5090 机器；不要求 sm_120）。
# 用法：PYTHON=<DMC 环境 python> H1_PYTHON=<H1 环境 python> bash experiments/sac_backbone/preflight_sac.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
PY=${PYTHON:-python}; H1=${H1_PYTHON:?需要设置 H1_PYTHON}
export MUJOCO_GL=${MUJOCO_GL:-egl} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p appg_results/preflight_sac
echo "== 1/5 环境快照"; PYTHON=$PY bash experiments/online_tests/env_snapshot.sh; PYTHON=$H1 bash experiments/online_tests/env_snapshot.sh
echo "== 2/5 GPU 与 torch"
for P in $PY $H1; do $P - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA 不可用"
cap = torch.cuda.get_device_capability(0); arch = f"sm_{cap[0]}{cap[1]}"
print(torch.__version__, torch.cuda.get_device_name(0), arch)
assert arch in torch.cuda.get_arch_list(), f"torch 不支持 {arch}: {torch.cuda.get_arch_list()}"
x = torch.randn(1024, 1024, device="cuda"); print("matmul ok", float((x @ x).sum()) == float((x @ x).sum()))
PY
done
echo "== 3/5 humanoid-bench commit 与环境创建"
$H1 - <<'PY'
import os, subprocess, humanoid_bench
d = os.path.dirname(os.path.dirname(humanoid_bench.__file__))
c = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
assert c.startswith("cb1189039151"), f"humanoid-bench commit 不一致: {c}"; print("humanoid-bench", c)
PY
$PY -c "import sys; sys.path.insert(0,'src'); from return_decomp.envs import make_env; make_env('dm_control/humanoid-walk-v0',0,0,False,'')(); print('humanoid-walk ok')"
$H1 -c "import sys; sys.path.insert(0,'src'); from return_decomp.envs import make_env; make_env('h1hand-walk-v0',0,0,False,'')(); print('h1hand-walk ok')"
echo "== 4/5 单元测试（SAC 目标与熵项，不含慢速冒烟）"
$PY -m pytest -q -p no:cacheprovider tests/test_sac.py -k "not short_training" 2>&1 | tail -3
echo "== 5/5 短训练（3000 步）并测速"
for spec in "$PY dm_control/humanoid-walk-v0 huber" "$PY dm_control/humanoid-walk-v0 c51" "$H1 h1hand-walk-v0 mean_ce"; do
  set -- $spec; start=$(date +%s)
  $1 train_sac.py --critic-variant $3 --env-id $2 --total-timesteps 3000 --learning-starts 1000 --eval-frequency 3000 \
     --eval-episodes 1 --v-min -10 --v-max 40 --no-track --experiment-stage preflight-sac \
     --output-dir appg_results/preflight_sac/outputs | tail -1
  echo "   用时 $(( $(date +%s) - start )) s : $2 $3"
done
echo "SAC preflight 全部通过。"
