#!/bin/bash
# 本地使用：生成 SAC 包 dist/sac_bundle_<日期>.tar.gz
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
STAMP=$(date +%Y%m%d_%H%M%S); OUT=dist/sac_bundle_$STAMP; mkdir -p "$OUT/tests" "$OUT/experiments/online_tests" "$OUT/experiments/sac_backbone"
cp -r src train.py train_sac.py pyproject.toml "$OUT/"
cp tests/test_sac.py "$OUT/tests/"
cp experiments/online_tests/{run_queue.py,curves.py,env_snapshot.sh,pack_results.sh,requirements-online-tests.txt,requirements-h1.txt} "$OUT/experiments/online_tests/"
cp experiments/sac_backbone/{README.md,PROTOCOL.md,PROGRESS_LOG.md,jobs.py,decide_stage.py,preflight_sac.sh} "$OUT/experiments/sac_backbone/"
cp experiments/sac_backbone/README.md "$OUT/README_SAC.md"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
(cd "$OUT" && find . -type f ! -name BUNDLE_SHA256.txt -print0 | sort -z | xargs -0 sha256sum > BUNDLE_SHA256.txt)
(cd dist && mv "sac_bundle_$STAMP" sac_bundle && tar -czf "sac_bundle_$STAMP.tar.gz" sac_bundle && rm -rf sac_bundle && sha256sum "sac_bundle_$STAMP.tar.gz" | tee "sac_bundle_$STAMP.tar.gz.sha256")
