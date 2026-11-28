#!/bin/bash
# 开跑前检查（约 5–10 分钟）。任何一步失败都先不要启动正式队列。
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
PY=${PYTHON:-python}
mkdir -p appg_results/preflight
echo "== 1/5 环境快照"; PYTHON=$PY bash experiments/online_tests/env_snapshot.sh
echo "== 2/5 GPU 与 torch（5090 需要 torch>=2.7 且 arch_list 含 sm_120）"
$PY - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA 不可用"
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print("arch_list:", torch.cuda.get_arch_list())
assert "sm_120" in torch.cuda.get_arch_list(), "缺少 sm_120 支持"
x = torch.randn(2048, 2048, device="cuda"); y = (x @ x).sum().item(); print("matmul ok", y == y)
EOF
echo "== 3/5 环境创建（dm_control humanoid-walk）"
$PY - <<'EOF'
import sys; sys.path.insert(0, "src")
from return_decomp.envs import make_env
env = make_env("dm_control/humanoid-walk-v0", 0, 0, False, "")()
obs, _ = env.reset(seed=0); obs, r, *_ = env.step(env.action_space.sample()); print("env ok", obs.shape, float(r))
EOF
echo "== 4/5 单元测试（不含慢速冒烟）"
$PY -m pytest -q -p no:cacheprovider tests/test_online_tests.py -k "not smoke" 2>&1 | tail -3
echo "== 5/5 GPU 短训练：每种新配置 3000 步，并测速"
for extra in "--critic-variant mean_ce --critic-optimizer sgd --critic-lr 0.3" \
             "--critic-variant split_brier_head_ce_trunk" \
             "--critic-variant split_ce_head_brier_trunk" \
             "--critic-variant cat_huber --reward-scale 10 --v-min -100 --v-max 400"; do
  start=$(date +%s)
  $PY train.py $extra --env-id dm_control/humanoid-walk-v0 --total-timesteps 3000 --learning-starts 1000 \
      --eval-frequency 3000 --eval-episodes 1 --no-track --experiment-stage preflight \
      --output-dir appg_results/preflight/outputs | tail -1
  echo "   用时 $(( $(date +%s) - start )) s : $extra"
done
echo "preflight 全部通过。把上面 5/5 的单次用时记到 PROGRESS_LOG.md，用于估计 --per-gpu。"
