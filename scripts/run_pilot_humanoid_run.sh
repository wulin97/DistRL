#!/usr/bin/env bash
set -euo pipefail

# P2b：可选第三任务，只在两个核心任务结论不一致或需要补 embodiment 时运行。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${CONDA_DEFAULT_ENV:-}" != "rl" ]]; then
  echo "提示：Humanoid-Run 计划在 conda 环境 rl 中运行；当前为 ${CONDA_DEFAULT_ENV:-未激活}。" >&2
fi

export TASKS="dm_control/humanoid-run-v0"
export VARIANTS="mse mse_clip huber mean_ce c51"
export SEEDS="0 1 2"
export TOTAL_TIMESTEPS=1000000
export NUM_ENVS=8
export EXPERIMENT_STAGE="pilot-third-task"
export WANDB_PROJECT="return-decomp-td3-pilot-v1"

exec "${SCRIPT_DIR}/launch_matrix.sh"
