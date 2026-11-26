#!/usr/bin/env bash
set -euo pipefail

# 兼容入口：可通过环境变量自定义矩阵；新实验优先使用按任务命名的脚本。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TASKS=${TASKS:-"dm_control/dog-run-v0"}
export VARIANTS=${VARIANTS:-"mse mse_clip huber mean_ce c51"}
export SEEDS=${SEEDS:-"0 1 2"}
export TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS:-1000000}
export NUM_ENVS=${NUM_ENVS:-8}
export EXPERIMENT_STAGE=${EXPERIMENT_STAGE:-pilot}
export WANDB_PROJECT=${WANDB_PROJECT:-return-decomp-td3-pilot-v1}

exec "${SCRIPT_DIR}/launch_matrix.sh"
