#!/usr/bin/env bash
set -euo pipefail

# P2：DMC Dog-Run，五种方法、三个种子、每个任务 100 万 vector steps。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${CONDA_DEFAULT_ENV:-}" != "rl" ]]; then
  echo "提示：Dog-Run 计划在 conda 环境 rl 中运行；当前为 ${CONDA_DEFAULT_ENV:-未激活}。" >&2
fi

export TASKS="dm_control/dog-run-v0"
export VARIANTS="mse mse_clip huber mean_ce c51"
export SEEDS="0 1 2"
export TOTAL_TIMESTEPS=1000000
export NUM_ENVS=8
export EXPERIMENT_STAGE="pilot"
export WANDB_PROJECT="return-decomp-td3-pilot-v1"

exec "${SCRIPT_DIR}/launch_matrix.sh"
