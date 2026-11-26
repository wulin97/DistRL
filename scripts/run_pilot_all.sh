#!/usr/bin/env bash
set -uo pipefail

# 在一个长期运行的监督进程中依次完成两个 P2 核心任务矩阵。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

GPUS=${GPUS:-"0 1"}
JOBS_PER_GPU=${JOBS_PER_GPU:-6}
SUPERVISOR_LOG=${SUPERVISOR_LOG:-outputs/launcher_logs/pilot_supervisor.log}
mkdir -p "$(dirname "${SUPERVISOR_LOG}")"
exec > >(tee -a "${SUPERVISOR_LOG}") 2>&1

echo "[$(date --iso-8601=seconds)] 开始 P2 核心矩阵：GPUS=${GPUS}，每卡并发=${JOBS_PER_GPU}。"

CONDA_BASE=$(conda info --base)
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"

overall_status=0

echo "[$(date --iso-8601=seconds)] 启动 Dog-Run 的 15 个任务。"
conda activate rl
GPUS="${GPUS}" JOBS_PER_GPU="${JOBS_PER_GPU}" bash "${SCRIPT_DIR}/run_pilot_dog_run.sh" || overall_status=1
conda deactivate

echo "[$(date --iso-8601=seconds)] 启动 H1Hand-Pole 的 15 个任务。"
conda activate humanoidbench
GPUS="${GPUS}" JOBS_PER_GPU="${JOBS_PER_GPU}" bash "${SCRIPT_DIR}/run_pilot_h1hand_pole.sh" || overall_status=1
conda deactivate

if [[ "${overall_status}" == "0" ]]; then
  echo "[$(date --iso-8601=seconds)] P2 核心矩阵全部完成。"
else
  echo "[$(date --iso-8601=seconds)] P2 核心矩阵已结束，但至少有一个任务失败；请检查单任务日志。" >&2
fi

exit "${overall_status}"
