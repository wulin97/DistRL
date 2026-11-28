#!/bin/bash
# 记录运行环境（每次开跑前、以及换机器/换环境后都执行一次）。输出到 appg_results/env/<时间戳>/
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
PY=${PYTHON:-python}
D=appg_results/env/$(date +%Y%m%d_%H%M%S); mkdir -p "$D"
hostname > "$D/hostname.txt"; date > "$D/date.txt"; uname -a > "$D/uname.txt"
nvidia-smi > "$D/nvidia-smi.txt" 2>&1
nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv > "$D/gpus.csv" 2>&1
lscpu > "$D/lscpu.txt" 2>&1; free -g > "$D/memory.txt" 2>&1; df -h . > "$D/disk.txt" 2>&1
$PY --version > "$D/python.txt" 2>&1; which $PY >> "$D/python.txt"
$PY -m pip freeze > "$D/pip_freeze.txt" 2>&1
$PY - > "$D/torch.txt" 2>&1 <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("available", torch.cuda.is_available(), "count", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
print("arch_list", torch.cuda.get_arch_list())
EOF
# 代码指纹：确认服务器上跑的就是打包时的代码
find src train.py experiments/online_tests -type f \( -name '*.py' -o -name '*.sh' -o -name '*.md' -o -name '*.json' \) \
  ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum > "$D/code_sha256.txt"
echo "环境快照已写入 $D"
