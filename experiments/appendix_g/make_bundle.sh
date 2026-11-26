#!/bin/bash
# 本地使用：生成带去服务器的代码包 dist/appg_bundle_<日期>.tar.gz
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
NAME=${1:-appg_bundle}
STAMP=$(date +%Y%m%d_%H%M%S); OUT=dist/${NAME}_$STAMP; mkdir -p "$OUT"
cp -r src train.py pyproject.toml "$OUT/"
mkdir -p "$OUT/tests" "$OUT/experiments/appendix_g"
cp tests/test_appendix_g.py "$OUT/tests/"
cp experiments/appendix_g/{README.md,README_SUPPLEMENT.md,PROTOCOL.md,PROGRESS_LOG.md,requirements-appg.txt,requirements-h1.txt,jobs.py,run_queue.py,select_pilot_lr.py,curves.py,analyze_appg.py,preflight.sh,preflight_supplement.sh,env_snapshot.sh,pack_results.sh} "$OUT/experiments/appendix_g/"
cp experiments/appendix_g/README.md "$OUT/README_APPG.md"; cp experiments/appendix_g/README_SUPPLEMENT.md "$OUT/README_SUPPLEMENT.md"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
(cd "$OUT" && find . -type f ! -name BUNDLE_SHA256.txt -print0 | sort -z | xargs -0 sha256sum > BUNDLE_SHA256.txt)
echo "bundle_created: $STAMP" > "$OUT/BUNDLE_INFO.txt"; echo "source_host: $(hostname)" >> "$OUT/BUNDLE_INFO.txt"
(cd dist && mv "${NAME}_$STAMP" "$NAME" && tar -czf "${NAME}_$STAMP.tar.gz" "$NAME" && rm -rf "$NAME" && sha256sum "${NAME}_$STAMP.tar.gz" | tee "${NAME}_$STAMP.tar.gz.sha256")
