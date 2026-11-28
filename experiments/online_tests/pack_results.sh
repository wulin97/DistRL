#!/bin/bash
# 打包结果带回本地分析。默认包含 checkpoint（250k 与终点，每个约 2.3 MB）；加 --no-ckpt 可去掉。
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
PY=${PYTHON:-python}
CKPT=1; [ "$1" = "--no-ckpt" ] && CKPT=0
$PY experiments/online_tests/curves.py || echo "WARN: curves.json 生成失败，仍打包原始事件文件"
PYTHON=$PY bash experiments/online_tests/env_snapshot.sh > /dev/null
NAME=appg_results_$(hostname)_$(date +%Y%m%d_%H%M%S)
LIST=$(mktemp)
{
  echo appg_results
  echo experiments/online_tests/PROGRESS_LOG.md
  echo experiments/sac_backbone/PROGRESS_LOG.md
  echo experiments/sac_backbone/STAGE_DECISION.json
  echo experiments/online_tests/chosen_lr.json
  ls -d outputs/runs/appg-* outputs/runs/sac-* 2>/dev/null
  [ $CKPT = 1 ] && ls -d outputs/checkpoints/appg-* outputs/checkpoints/sac-* 2>/dev/null
} | while read p; do [ -e "$p" ] && echo "$p"; done > "$LIST"
tar -czf "$NAME.tar.gz" -T "$LIST"
rm -f "$LIST"
sha256sum "$NAME.tar.gz" | tee "$NAME.tar.gz.sha256"
echo "已生成 $ROOT/$NAME.tar.gz —— 连同 .sha256 一起拷回本地。"
