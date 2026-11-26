#!/usr/bin/env bash
set -euo pipefail

# 通用矩阵调度器。任务包装脚本负责给出实验阶段、环境和预算。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

TASKS=${TASKS:-"dm_control/dog-run-v0"}
VARIANTS=${VARIANTS:-"mse mse_clip huber mean_ce c51"}
SEEDS=${SEEDS:-"0 1 2"}
TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS:-1000000}
NUM_ENVS=${NUM_ENVS:-8}
GPUS=${GPUS:-"0"}
JOBS_PER_GPU=${JOBS_PER_GPU:-1}
PYTHON_BIN=${PYTHON_BIN:-python}
EXPERIMENT_STAGE=${EXPERIMENT_STAGE:-pilot}
WANDB_PROJECT=${WANDB_PROJECT:-return-decomp-td3-pilot-v1}
WANDB_ENTITY=${WANDB_ENTITY:-}
TRACK=${TRACK:-1}
SAVE_MODEL=${SAVE_MODEL:-0}
SAVE_FREQUENCY=${SAVE_FREQUENCY:-500000}
LOG_ROOT=${LOG_ROOT:-outputs/launcher_logs}
DRY_RUN=${DRY_RUN:-0}

read -r -a gpu_list <<< "${GPUS}"
if (( ${#gpu_list[@]} == 0 )); then
  echo "错误：GPUS 不能为空。" >&2
  exit 2
fi
if [[ ! "${JOBS_PER_GPU}" =~ ^[1-9][0-9]*$ ]]; then
  echo "错误：JOBS_PER_GPU 必须是正整数。" >&2
  exit 2
fi

# 把每张 GPU 展开成固定数量的并发槽位；超出的任务按批次排队。
slot_gpus=()
for ((slot = 0; slot < JOBS_PER_GPU; slot++)); do
  for gpu in "${gpu_list[@]}"; do
    slot_gpus+=("${gpu}")
  done
done

mkdir -p "${LOG_ROOT}"

# 打印 shell 可复现命令，同时保留每个参数的边界。
print_command() {
  printf 'CUDA_VISIBLE_DEVICES=%q ' "$1"
  shift
  printf '%q ' "$@"
  printf '\n'
}

# 等待当前 GPU 批次结束，并汇总失败任务。
wait_batch() {
  local failed=0
  local index
  for index in "${!batch_pids[@]}"; do
    if ! wait "${batch_pids[$index]}"; then
      echo "失败：${batch_labels[$index]}，日志：${batch_logs[$index]}" >&2
      failed=1
    else
      echo "完成：${batch_labels[$index]}"
    fi
  done
  batch_pids=()
  batch_labels=()
  batch_logs=()
  return "${failed}"
}

batch_pids=()
batch_labels=()
batch_logs=()
gpu_cursor=0
failure_seen=0

for task in ${TASKS}; do
  safe_task=${task//\//_}
  for variant in ${VARIANTS}; do
    for seed in ${SEEDS}; do
      gpu=${slot_gpus[$((gpu_cursor % ${#slot_gpus[@]}))]}
      label="${EXPERIMENT_STAGE}__${safe_task}__${variant}__seed${seed}"
      log_file="${LOG_ROOT}/${label}.log"

      command=(
        "${PYTHON_BIN}" train.py
        --env-id "${task}"
        --critic-variant "${variant}"
        --seed "${seed}"
        --total-timesteps "${TOTAL_TIMESTEPS}"
        --num-envs "${NUM_ENVS}"
        --experiment-stage "${EXPERIMENT_STAGE}"
        --wandb-project-name "${WANDB_PROJECT}"
      )

      if [[ -n "${WANDB_ENTITY}" ]]; then
        command+=(--wandb-entity "${WANDB_ENTITY}")
      fi
      if [[ "${TRACK}" == "1" ]]; then
        command+=(--track)
      fi
      if [[ "${SAVE_MODEL}" == "1" ]]; then
        command+=(--save-model --save-frequency "${SAVE_FREQUENCY}")
      fi

      echo "准备：${label} | GPU ${gpu}"
      if [[ "${DRY_RUN}" == "1" ]]; then
        print_command "${gpu}" "${command[@]}"
      else
        CUDA_DEVICE_ORDER=PCI_BUS_ID \
        CUDA_VISIBLE_DEVICES="${gpu}" \
        MUJOCO_EGL_DEVICE_ID="${gpu}" \
        MUJOCO_GL=egl \
        JAX_PLATFORMS=cpu \
        XLA_PYTHON_CLIENT_PREALLOCATE=false \
          "${command[@]}" >"${log_file}" 2>&1 &
        batch_pids+=("$!")
        batch_labels+=("${label}")
        batch_logs+=("${log_file}")
      fi

      gpu_cursor=$((gpu_cursor + 1))

      # 达到全部 GPU 槽位上限后等待当前批次，再继续启动排队任务。
      if [[ "${DRY_RUN}" != "1" && ${#batch_pids[@]} -eq ${#slot_gpus[@]} ]]; then
        if ! wait_batch; then
          failure_seen=1
        fi
      fi
    done
  done
done

if [[ "${DRY_RUN}" != "1" && ${#batch_pids[@]} -gt 0 ]]; then
  if ! wait_batch; then
    failure_seen=1
  fi
fi

if [[ "${failure_seen}" == "1" ]]; then
  echo "矩阵中至少有一个任务失败。" >&2
  exit 1
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "干运行完成：以上命令均未执行。"
else
  echo "矩阵运行完成。"
fi
