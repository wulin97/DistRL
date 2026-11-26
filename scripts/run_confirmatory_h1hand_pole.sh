#!/usr/bin/env bash
set -euo pipefail

# P4：H1Hand-Pole 正式确认实验，五种方法、五个种子、2,000,001 vector steps。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${CONDA_DEFAULT_ENV:-}" != "humanoidbench" ]]; then
  echo "提示：H1Hand-Pole 计划在 conda 环境 humanoidbench 中运行；当前为 ${CONDA_DEFAULT_ENV:-未激活}。" >&2
fi

export TASKS="h1hand-pole-v0"
export VARIANTS="mse mse_clip huber mean_ce c51"
export SEEDS="0 1 2 3 4"
export TOTAL_TIMESTEPS=2000001
export NUM_ENVS=8
export EXPERIMENT_STAGE="confirmatory"
export WANDB_PROJECT="return-decomp-td3-confirmatory-v1"
export SAVE_MODEL=1
export SAVE_FREQUENCY=500000

exec "${SCRIPT_DIR}/launch_matrix.sh"
