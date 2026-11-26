#!/usr/bin/env bash
set -uo pipefail

# DDL 前的连续实验队列：先校准 categorical support，再补 scalar 五种子证据。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

GPUS=(0 1)
LOG_DIR="outputs/launcher_logs/followups"
SUPERVISOR_LOG="${LOG_DIR}/followup_supervisor.log"
mkdir -p "${LOG_DIR}"
exec > >(tee -a "${SUPERVISOR_LOG}") 2>&1

pids=()
labels=()
logs=()
failures=0
job_index=0

launch_one() {
  local conda_env=$1
  local env_id=$2
  local variant=$3
  local seed=$4
  local total_steps=$5
  local stage=$6
  local project=$7
  local v_max=$8
  local gpu=${GPUS[$((job_index % ${#GPUS[@]}))]}
  local safe_env=${env_id//\//_}
  local label="${stage}__${safe_env}__${variant}__seed${seed}"
  local log_file="${LOG_DIR}/${label}.log"

  echo "[$(date --iso-8601=seconds)] 启动 ${label}，物理 GPU ${gpu}，v_max=${v_max}。"
  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES="${gpu}" \
  MUJOCO_EGL_DEVICE_ID="${gpu}" \
  MUJOCO_GL=egl \
  JAX_PLATFORMS=cpu \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
    conda run --no-capture-output -n "${conda_env}" python train.py \
      --env-id "${env_id}" \
      --critic-variant "${variant}" \
      --seed "${seed}" \
      --total-timesteps "${total_steps}" \
      --num-envs 8 \
      --eval-frequency 100000 \
      --v-min -10 \
      --v-max "${v_max}" \
      --experiment-stage "${stage}" \
      --wandb-project-name "${project}" \
      --track >"${log_file}" 2>&1 &

  pids+=("$!")
  labels+=("${label}")
  logs+=("${log_file}")
  job_index=$((job_index + 1))
}

wait_batch() {
  local index
  for index in "${!pids[@]}"; do
    if wait "${pids[$index]}"; then
      echo "[$(date --iso-8601=seconds)] 完成 ${labels[$index]}。"
    else
      echo "[$(date --iso-8601=seconds)] 失败 ${labels[$index]}，日志：${logs[$index]}。" >&2
      failures=$((failures + 1))
    fi
  done
  pids=()
  labels=()
  logs=()
}

echo "[$(date --iso-8601=seconds)] 第一批：categorical support calibration，共 12 runs。"
for task in "dm_control/dog-run-v0:rl" "h1hand-pole-v0:humanoidbench"; do
  env_id=${task%%:*}
  conda_env=${task##*:}
  for variant in mean_ce c51; do
    for v_max in 40 60 100; do
      launch_one "${conda_env}" "${env_id}" "${variant}" 0 300000 \
        "support-vmax${v_max}" "return-decomp-td3-support-sweep-v1" "${v_max}"
    done
  done
done
wait_batch

echo "[$(date --iso-8601=seconds)] 第二批：scalar methods 的 seeds 3–4，共 12 runs。"
job_index=0
for task in "dm_control/dog-run-v0:rl" "h1hand-pole-v0:humanoidbench"; do
  env_id=${task%%:*}
  conda_env=${task##*:}
  for variant in mse mse_clip huber; do
    for seed in 3 4; do
      launch_one "${conda_env}" "${env_id}" "${variant}" "${seed}" 1000000 \
        "pilot-extension" "return-decomp-td3-pilot-v1" 30
    done
  done
done
wait_batch

if (( failures > 0 )); then
  echo "[$(date --iso-8601=seconds)] 后续队列结束，共 ${failures} 个任务失败。" >&2
  exit 1
fi

echo "[$(date --iso-8601=seconds)] 后续队列的 24 个任务全部完成。"
